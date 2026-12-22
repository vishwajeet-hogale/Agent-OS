"""End to end: echo graph, gateway, LangGraph streaming, adapter and sinks on the fake LLM."""

import json

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.context import AgentContext
from app.agents.echo.graph import NAME, build_graph
from app.runtime import run_graph
from app.streaming.events import RunDone, StageEnd, StageStart, Thinking, Token
from app.streaming.sinks import CollectingSink, JsonlSink, MultiSink
from tests.conftest import stream_reply


async def test_echo_streams_thinking_and_tokens(fake_llm, gateway_factory, tmp_path):
    fake_llm.handler = lambda body: stream_reply("Hello there, friend.", reasoning="greet")
    gw = gateway_factory()
    graph = build_graph(AgentContext(gw.settings, gw), checkpointer=InMemorySaver())
    collect = CollectingSink()
    log_path = tmp_path / "run.jsonl"
    jsonl = JsonlSink(log_path)
    outcome = await run_graph(
        graph,
        {"messages": [HumanMessage(content="hi")]},
        settings=gw.settings,
        sink=MultiSink(collect, jsonl),
        thread_id="t1",
        root_agent=NAME,
        intent="chat",
    )
    await jsonl.close()

    kinds = [type(e) for e in collect.events]
    assert outcome.status == "ok"
    assert outcome.final == "Hello there, friend."
    assert kinds[0] is StageStart and kinds[-1] is RunDone
    assert StageEnd in kinds
    assert "".join(e.text for e in collect.events if isinstance(e, Thinking)) == "greet"
    tokens = [e for e in collect.events if isinstance(e, Token)]
    assert len(tokens) > 1  # streamed, not one blob
    assert all(e.agent == NAME and e.node == "chat" for e in tokens)

    # the stored message is clean: no thinking in content or kwargs
    state = await graph.aget_state({"configurable": {"thread_id": "t1"}})
    last = state.values["messages"][-1]
    assert last.content == "Hello there, friend."
    assert "reasoning_content" not in last.additional_kwargs

    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    types = [line["type"] for line in lines]
    assert "message" in types and "thinking" in types and types[-1] == "run_done"
    thinking_line = next(line for line in lines if line["type"] == "thinking")
    assert thinking_line["chars"] == 5 and "text" not in thinking_line


async def test_echo_failure_becomes_error_event(fake_llm, gateway_factory):
    fake_llm.handler = lambda body: (500, {"error": {"message": "boom"}})
    gw = gateway_factory()
    graph = build_graph(AgentContext(gw.settings, gw), checkpointer=InMemorySaver())
    collect = CollectingSink()
    outcome = await run_graph(
        graph,
        {"messages": [HumanMessage(content="hi")]},
        settings=gw.settings,
        sink=collect,
        thread_id="t2",
        root_agent=NAME,
        intent="chat",
    )
    assert outcome.status == "error"
    assert isinstance(collect.events[-1], RunDone) and collect.events[-1].status == "error"
