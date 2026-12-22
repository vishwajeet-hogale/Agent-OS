"""Inbox watcher: read Gmail (read-only) -> match senders to contacts -> classify -> statuses.

It never sends anything. Due follow-ups are listed in the result; the scheduled job then starts
an outreach run for each, which stops at my approval (see app/scheduler/jobs.py).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.inbox_watcher.schemas import Due, InboxInput, InboxResult, Reply, ReplyClass
from app.llm.structured import StructuredOutputError, structured
from app.observability.redact import without_tracing
from app.prompts import load_prompt
from app.registry.tools import REGISTRY, ToolError

NAME = "inbox_watcher"
AWAITING = ("sent", "follow_up_1", "follow_up_2")
LABEL_STATUS = {"interested": "replied", "other": "replied", "rejection": "closed"}


class State(TypedDict, total=False):
    input: dict
    matches: list[dict]
    checked: int
    replies: list[dict]
    notes: list[str]
    result: dict


async def classify_reply(ctx: AgentContext, text: str, config: RunnableConfig | None) -> ReplyClass:
    """Label one reply (also used by `agent-os eval inbox_classify`)."""
    return await structured(
        ctx.gateway,
        ReplyClass,
        [
            SystemMessage(content=load_prompt(__file__, "classify.md")),
            HumanMessage(content=text or "(empty)"),
        ],
        node="inbox_classify",
        config=config,
        thinking=ctx.thinking("inbox_classify"),
    )


def build_graph(ctx: AgentContext, checkpointer=None):
    tools = ctx.tools
    assert tools is not None
    cfg = ctx.settings.inbox

    async def fetch(state: State, config: RunnableConfig) -> dict:
        if "gmail.search_threads" not in REGISTRY:
            return {
                "matches": [],
                "checked": 0,
                "notes": ["Gmail is not connected: run `agent-os gmail auth`, then check again"],
            }
        days = (
            InboxInput.model_validate(state.get("input") or {}).lookback_days or cfg.lookback_days
        )
        try:
            threads = await tools.call(
                "gmail.search_threads",
                {"query": f"in:inbox -from:me newer_than:{days}d", "max_results": cfg.max_threads},
                config=config,
            )
        except ToolError as e:
            return {"matches": [], "checked": 0, "notes": [f"Gmail unavailable: {e}"]}
        by_email: dict[str, list[dict]] = {}
        for t in threads:
            by_email.setdefault(t["from_email"], []).append(t)
        known = await tools.call("contacts.by_emails", {"emails": list(by_email)}, config=config)
        matches = []
        for k in known:
            o = k["outreach"] or {}
            if o.get("status") not in AWAITING:
                continue
            email = (k["contact"]["email"] or "").lower()
            latest = by_email[email][0]  # Gmail lists newest first
            if f"ooo:{latest['thread_id']}" in (o.get("notes") or ""):
                continue  # this out-of-office reply was already handled
            matches.append({**k, "thread": latest})
        return {"matches": matches[: cfg.max_classify], "checked": len(threads)}

    async def classify(state: State, config: RunnableConfig) -> dict:
        replies, notes = [], list(state.get("notes") or [])
        # received email text stays out of traces unless I opt in to tracing drafts
        llm_config = config if ctx.settings.langfuse.trace_drafts else without_tracing(config)
        for m in state.get("matches") or []:
            c, o, t = m["contact"], m["outreach"] or {}, m["thread"]
            th = await tools.call("gmail.get_thread", {"thread_id": t["thread_id"]}, config=config)
            theirs = [x for x in th["messages"] if x["from_email"] == c["email"].lower()]
            text = (theirs[-1] if theirs else th["messages"][-1])["email_text"][:2000]
            try:
                out = await classify_reply(ctx, text, llm_config)
            except StructuredOutputError as e:
                notes.append(f"could not classify the reply from {c['name']} ({e.last_error})")
                continue
            changes: dict = {}
            note = f"reply: {out.label} ({out.reason})"
            if out.label == "out_of_office":
                note += f" ooo:{t['thread_id']}"
                if o.get("next_follow_up_at"):
                    pushed = datetime.now(UTC) + timedelta(days=cfg.ooo_delay_days)
                    changes["next_follow_up_at"] = pushed.isoformat()
            else:
                changes["status"] = LABEL_STATUS[out.label]
                changes["next_follow_up_at"] = None
            if not o.get("gmail_thread_id"):
                changes["gmail_thread_id"] = t["thread_id"]
            updated = await tools.call(
                "outreach.update",
                {"contact_id": c["id"], "changes": changes, "note": note},
                config=config,
            )
            replies.append(
                Reply(
                    contact_id=c["id"],
                    name=c["name"],
                    email=c["email"],
                    company=c.get("company"),
                    label=out.label,
                    reason=out.reason,
                    thread_id=t["thread_id"],
                    new_status=updated.get("status"),
                ).model_dump()
            )
        return {"replies": replies, "notes": notes}

    async def due(state: State, config: RunnableConfig) -> dict:
        rows = await tools.call(
            "outreach.due_follow_ups",
            {"limit": ctx.settings.outreach.max_sends_per_day},
            config=config,
        )
        result = InboxResult(
            checked_threads=state.get("checked", 0),
            replies=[Reply.model_validate(r) for r in state.get("replies") or []],
            due=[
                Due(
                    contact_id=r["contact"]["id"],
                    name=r["contact"]["name"],
                    company=r["contact"].get("company"),
                    status=r["outreach"]["status"],
                    due=r["outreach"].get("next_follow_up_at"),
                )
                for r in rows
            ],
            notes=list(state.get("notes") or []),
        )
        return {"result": result.model_dump()}

    g = StateGraph(State)
    g.add_node("fetch", fetch)
    g.add_node("classify", classify)
    g.add_node("due", due)
    g.add_edge(START, "fetch")
    g.add_edge("fetch", "classify")
    g.add_edge("classify", "due")
    g.add_edge("due", END)
    return g.compile(checkpointer=checkpointer, name=NAME)


def summarize(result: dict) -> str:
    r = InboxResult.model_validate(result)
    parts = []
    if r.replies:
        lines = "; ".join(f"{x.name} ({x.label})" for x in r.replies)
        parts.append(f"{len(r.replies)} new repl{'y' if len(r.replies) == 1 else 'ies'}: {lines}")
    else:
        parts.append(f"No new replies in {r.checked_threads} inbox threads")
    if r.due:
        parts.append(f"{len(r.due)} follow-up(s) due: " + ", ".join(d.name for d in r.due[:5]))
    parts += r.notes
    return ". ".join(parts) + "."
