"""Memory curator: recent activity -> proposed memory.md diff -> my approval -> write.

The write goes through `memory.write`, which needs an approval token and is limited to
paths.allowlist. Scheduled nightly; the proposal waits in `agent-os approvals`.
"""

from __future__ import annotations

import difflib
import re
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.context import AgentContext
from app.agents.memory_curator.schemas import MemoryInput, MemoryResult, MemoryUpdate
from app.llm.structured import StructuredOutputError, structured
from app.observability.redact import Sealed
from app.prompts import load_prompt
from app.registry.tools import ToolError
from app.tools.memory import content_hash, read_memory

NAME = "memory_curator"
HEADER = "# Memory\n\nDurable facts about me, curated by agent-os (every change approved by me).\n"
SECRETISH = re.compile(
    r"(@[\w.-]+\.\w+|\b(?:sk|pk)-[\w-]{8,}|password|token|\+?\d[\d\s().-]{8,}\d)", re.I
)


class State(TypedDict, total=False):
    input: dict
    runs: list[dict]
    proposal: dict
    decision: dict
    result: dict


def _key(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lstrip("-*").strip().lower())


def apply_update(current: str, upd: MemoryUpdate) -> tuple[str, list[str], list[str]]:
    """New content, lines added, lines removed. Pure, so it is easy to test."""
    lines = current.splitlines() if current.strip() else HEADER.splitlines()
    have = {_key(x) for x in lines if x.strip()}
    gone = {_key(r) for r in upd.remove if _key(r)}
    removed = [x for x in lines if x.strip() and _key(x) in gone and not x.startswith("#")]
    kept = [x for x in lines if x not in removed]
    added = []
    for fact in upd.add[:5]:
        fact = fact.strip().lstrip("-*").strip()
        if not fact or _key(fact) in have or SECRETISH.search(fact):
            continue
        have.add(_key(fact))
        added.append(f"- {fact}")
    content = "\n".join(kept).rstrip() + ("\n" + "\n".join(added) if added else "") + "\n"
    return content, added, removed


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None
    path = ctx.settings.paths.memory_file

    async def gather(state: State, config: RunnableConfig) -> dict:
        since = MemoryInput.model_validate(state.get("input") or {}).since
        act = await tools.call("memory.activity", {"since": since}, config=config)
        return {"runs": act["runs"]}

    async def propose(state: State, config: RunnableConfig) -> dict:
        runs = state.get("runs") or []
        if not runs:
            return {"result": MemoryResult(action="nothing", reason="no activity").model_dump()}
        current = read_memory(path)
        listing = "\n".join(
            f"- [{r['at'][:16]}] {r['intent']}: {r['request'] or '(scheduled)'} -> {r['summary']}"
            for r in runs[-60:]
        )
        msgs = [
            SystemMessage(content=load_prompt(__file__, "curate.md")),
            HumanMessage(
                content=f"# Current memory.md\n{current or '(empty)'}\n\n# Recent activity\n{listing}"
            ),
        ]
        try:
            upd = await structured(
                ctx.gateway,
                MemoryUpdate,
                msgs,
                node="memory_curator",
                config=config,
                thinking=ctx.thinking("memory_curator"),
            )
        except StructuredOutputError as e:
            return {"result": MemoryResult(action="failed", reason=str(e.last_error)).model_dump()}
        content, added, removed = apply_update(current, upd)
        if not added and not removed:
            return {
                "result": MemoryResult(
                    action="nothing", runs_read=len(runs), reason="nothing new worth keeping"
                ).model_dump()
            }
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile="memory.md",
                tofile="memory.md (proposed)",
            )
        )
        return {
            "proposal": {
                "content": content,
                "base_hash": content_hash(current),
                "diff": diff,
                "added": added,
                "removed": removed,
            }
        }

    def after_propose(state: State) -> str:
        return END if state.get("result") else "approve"

    async def approve(state: State) -> dict:
        p = state["proposal"]
        decision = interrupt(
            Sealed(
                kind="memory_diff",
                tool="memory.write",
                tool_args={"path": str(path), "content": p["content"], "base_hash": p["base_hash"]},
                diff=p["diff"],
                edit_field="content",
            )
        )
        if not isinstance(decision, dict):
            decision = {"decision": "rejected"}
        return {"decision": {k: decision.get(k) for k in ("decision", "token", "tool_args")}}

    async def write(state: State, config: RunnableConfig) -> dict:
        d, p = state.get("decision") or {}, state["proposal"]
        n = len(state.get("runs") or [])
        if d.get("decision") not in ("approved", "edited") or not d.get("token"):
            return {"result": MemoryResult(action="rejected", runs_read=n).model_dump()}
        try:
            await tools.call(
                "memory.write", d["tool_args"], approval_token=d["token"], config=config
            )
        except (ToolError, ValueError) as e:
            return {
                "result": MemoryResult(action="failed", runs_read=n, reason=str(e)).model_dump()
            }
        return {
            "result": MemoryResult(
                action="written", added=p["added"], removed=p["removed"], runs_read=n
            ).model_dump()
        }

    g = StateGraph(State)
    g.add_node("gather", gather)
    g.add_node("propose", propose)
    g.add_node("approve", approve)
    g.add_node("write", write)
    g.add_edge(START, "gather")
    g.add_edge("gather", "propose")
    g.add_conditional_edges("propose", after_propose, [END, "approve"])
    g.add_edge("approve", "write")
    g.add_edge("write", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


def summarize(result: dict) -> str:
    r = MemoryResult.model_validate(result)
    if r.action == "written":
        parts = []
        if r.added:
            parts.append("added " + "; ".join(a.lstrip("- ") for a in r.added))
        if r.removed:
            parts.append(f"removed {len(r.removed)} line(s)")
        return "Updated memory.md: " + ", ".join(parts) + "."
    if r.action == "rejected":
        return "memory.md unchanged (you rejected the proposal)."
    if r.action == "nothing":
        return f"memory.md unchanged: {r.reason}."
    return f"Memory update failed: {r.reason}"
