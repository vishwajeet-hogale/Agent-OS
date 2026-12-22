"""General chat: one node that answers with the local model, streaming tokens and thinking."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.general_chat.schemas import GeneralChatInput, GeneralChatResult
from app.memory.chat_store import format_hits, hit_from_dict
from app.prompts import load_prompt
from app.skills.loader import catalog, discover, skills_block
from app.tools.memory import read_memory

log = logging.getLogger(__name__)

NAME = "general_chat"
NODE = "chat"  # thinking.per_node key


class State(TypedDict, total=False):
    input: dict
    result: dict


def build_graph(ctx: AgentContext, checkpointer=None):
    system = load_prompt(__file__, "system.md")

    async def chat(state: State, config: RunnableConfig) -> dict:
        inp = GeneralChatInput.model_validate(state["input"])
        history = [
            HumanMessage(content=m["content"])
            if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in inp.history[-10:]
        ]
        recalled = await recall(ctx, inp.message, config)
        msgs = [
            SystemMessage(content=system_prompt(ctx, system, inp.message, recalled)),
            *history,
            HumanMessage(content=inp.message),
        ]
        res = await ctx.gateway.ainvoke(msgs, node=NODE, config=config, thinking=ctx.thinking(NODE))
        return {"result": GeneralChatResult(answer=res.content).model_dump()}

    g = StateGraph(State)
    g.add_node(NODE, chat)
    g.add_edge(START, NODE)
    g.add_edge(NODE, END)
    return g.compile(checkpointer=checkpointer, name=NAME)


async def recall(ctx: AgentContext, message: str, config: RunnableConfig) -> str:
    """Past chats relevant to this message, as prompt lines ('' if none or unavailable).
    The current thread's recent turns are skipped: they are already in the history."""
    cfg = ctx.settings.chat_memory
    if not (cfg.enabled and cfg.auto_recall) or ctx.tools is None:
        return ""
    if "chats.search" not in ctx.tools.allowed:
        return ""
    thread = (config.get("configurable") or {}).get("thread_id")
    try:
        hits = await ctx.tools.call(
            "chats.search",
            {"query": message, "k": cfg.recall_k, "exclude_thread": thread},
            config=config,
        )
    except Exception as e:  # memory is a bonus: never fail the answer over it
        log.info("chat recall unavailable: %s", e)
        return ""
    return format_hits([hit_from_dict(h) for h in hits], cfg.recall_chars)


def system_prompt(ctx: AgentContext, base: str, request: str, recalled: str = "") -> str:
    """Base prompt + memory.md + past chats + skills catalog and any skill relevant here."""
    parts = [base]
    if ctx.capabilities:
        parts.append("# Installed agents and tools (generated)\n" + ctx.capabilities)
    parts.append(load_prompt(Path(__file__).parent.parent, "guardrails.md"))
    mode = "DRY RUN (approved emails are not sent)" if ctx.settings.outreach.dry_run else "LIVE"
    parts.append(f"# Current mode\nOutreach: {mode}.")
    memory = read_memory(ctx.settings.paths.memory_file).strip()
    if memory:
        parts.append(f"# What you know about me (memory.md)\n{memory[:4000]}")
    if recalled:
        parts.append(
            "# From our past conversations (dated; may be outdated; use only if relevant, "
            "and say when you rely on it)\n" + recalled
        )
    skills = discover(ctx.settings.paths.skills)
    if cat := catalog(skills, NAME):
        parts.append(f"# Skills available\n{cat}")
    if block := skills_block(ctx.settings.paths.skills, NAME, request):
        parts.append(block)
    return "\n\n".join(parts)


def summarize(result: GeneralChatResult) -> str:
    return result.answer
