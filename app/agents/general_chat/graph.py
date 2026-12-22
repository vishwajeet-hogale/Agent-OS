"""General chat: one node that answers with the local model, streaming tokens and thinking."""

from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.agents.general_chat.schemas import GeneralChatInput, GeneralChatResult
from app.prompts import load_prompt
from app.skills.loader import catalog, discover, skills_block
from app.tools.memory import read_memory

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
        msgs = [
            SystemMessage(content=system_prompt(ctx, system, inp.message)),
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


def system_prompt(ctx: AgentContext, base: str, request: str) -> str:
    """Base prompt + memory.md + the skills catalog and any skill relevant to this request."""
    parts = [base]
    memory = read_memory(ctx.settings.paths.memory_file).strip()
    if memory:
        parts.append(f"# What you know about me (memory.md)\n{memory[:4000]}")
    skills = discover(ctx.settings.paths.skills)
    if cat := catalog(skills, NAME):
        parts.append(f"# Skills available\n{cat}")
    if block := skills_block(ctx.settings.paths.skills, NAME, request):
        parts.append(block)
    return "\n\n".join(parts)


def summarize(result: GeneralChatResult) -> str:
    return result.answer
