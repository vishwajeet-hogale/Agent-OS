"""Phase 1 echo agent: one node that answers with the local model, streaming tokens and thinking."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.agents.context import AgentContext
from app.prompts import load_prompt

NAME = "echo"
NODE = "chat"  # thinking.per_node key


class EchoState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(ctx: AgentContext, checkpointer: BaseCheckpointSaver | None = None):
    system = load_prompt(__file__, "system.md")

    async def chat(state: EchoState, config: RunnableConfig) -> dict:
        result = await ctx.gateway.ainvoke(
            [SystemMessage(content=system), *state["messages"]], node=NODE, config=config
        )
        return {"messages": [result.message]}

    builder = StateGraph(EchoState)
    builder.add_node(NODE, chat)
    builder.add_edge(START, NODE)
    builder.add_edge(NODE, END)
    return builder.compile(checkpointer=checkpointer, name=NAME)
