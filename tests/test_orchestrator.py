"""Orchestrator flows against the fake LLM, with resume tools replaced by fakes."""

import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.orchestrator.graph import build_orchestrator
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.runtime import run_graph
from app.streaming.events import ApprovalNeeded, StageStart, ToolCall, ToolResult
from app.streaming.sinks import CollectingSink
from tests.conftest import stream_reply

JD = (
    "We are hiring a perception engineer to build object detection and tracking for autonomous "
    "vehicles. Requirements: PyTorch, CUDA, sensor fusion, ROS, C++, 3+ years experience."
)


def scripted(intents: list[dict], chat_answer: str = "Hello!"):
    def handler(body):
        system = body["messages"][0]["content"]
        if system.startswith("You route"):
            return stream_reply(json.dumps({"intents": intents}))
        if system.startswith("Extract these fields"):
            return stream_reply("{}")
        if system.startswith("You match a job description"):
            return stream_reply(
                json.dumps(
                    {
                        "ranking": [
                            {"variant": "Perception", "reason": "detection and tracking match"},
                            {"variant": "Infra", "reason": "less relevant"},
                        ]
                    }
                )
            )
        if system.startswith("Extract up to 20 concrete keywords"):
            return stream_reply(json.dumps({"keywords": ["PyTorch", "ROS", "C++"]}))
        return stream_reply(chat_answer, reasoning="think")

    return handler


@pytest.fixture
def fake_resume_tools(monkeypatch):
    tool_registry.load_local_tools()

    async def fake_index(folder=None):
        return {
            "added": [],
            "updated": [],
            "removed": [],
            "unchanged": 2,
            "chunks": 20,
            "ivf_lists": 1,
        }

    async def fake_search(query, k_per_variant=3, top_n=80):
        return [
            {"variant": "Infra", "file_path": "/r/Infra.pdf", "score": 0.61, "chunks": ["k8s"]},
            {
                "variant": "Perception",
                "file_path": "/r/Perception.pdf",
                "score": 0.58,
                "chunks": ["detection, PyTorch"],
            },
        ]

    monkeypatch.setattr(tool_registry.REGISTRY["resumes.index"], "func", fake_index)
    monkeypatch.setattr(tool_registry.REGISTRY["resumes.search"], "func", fake_search)

    async def fake_text(variant):
        return "PyTorch CUDA detection tracking"

    monkeypatch.setattr("app.agents.resume_matcher.graph.resume_text", fake_text)


def orchestrator(gw):
    tool_registry.load_local_tools()
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    return build_orchestrator(gw.settings, gw, reg, checkpointer=InMemorySaver())


async def turn(graph, gw, thread, text=None, resume=None):
    sink = CollectingSink()
    out = await run_graph(
        graph,
        {"messages": [HumanMessage(content=text)]} if text else None,
        settings=gw.settings,
        sink=sink,
        thread_id=thread,
        root_agent="orchestrator",
        intent="chat",
        resume=resume,
    )
    return out, sink.events


async def test_general_chat_streams_once(fake_llm, gateway_factory):
    fake_llm.handler = scripted([{"intent": "general_chat", "confidence": 0.9}], "Hi there!")
    gw = gateway_factory()
    out, events = await turn(orchestrator(gw), gw, "t1", "hello")
    assert out.status == "ok" and out.final == "Hi there!"
    tokens = "".join(e.text for e in events if e.type == "token")
    assert tokens == "Hi there!"  # not streamed a second time by aggregate
    assert any(isinstance(e, StageStart) and e.agent == "general_chat" for e in events)


async def test_resume_match_asks_for_missing_jd_then_runs(
    fake_llm, gateway_factory, fake_resume_tools
):
    fake_llm.handler = scripted([{"intent": "match_resume", "confidence": 0.95}])
    gw = gateway_factory()
    graph = orchestrator(gw)
    out, events = await turn(graph, gw, "t2", "which resume should I use for a job?")
    assert out.status == "interrupted"
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert q.kind == "question" and "job description" in q.payload["question"]

    out, events = await turn(graph, gw, "t2", resume=JD)
    assert out.status == "ok"
    assert "Best match: Perception" in out.final  # model ranking beats raw similarity order
    assert "ROS" in out.final and "PyTorch" not in out.final.split("missing")[-1]
    names = [e.name for e in events if isinstance(e, ToolCall)]
    assert names == ["resumes.index", "resumes.search"]
    assert all(not e.is_error for e in events if isinstance(e, ToolResult))
    agents = {e.agent for e in events if isinstance(e, StageStart)}
    assert "resume_matcher" in agents


async def test_jd_path_in_prompt_fills_slot(fake_llm, gateway_factory, fake_resume_tools, tmp_path):
    jd = tmp_path / "jd.txt"
    jd.write_text(JD)
    fake_llm.handler = scripted([{"intent": "match_resume", "confidence": 0.9}])
    gw = gateway_factory()
    out, events = await turn(orchestrator(gw), gw, "t3", f"which resume for this JD: {jd}")
    assert out.status == "ok"
    calls = [e for e in events if isinstance(e, ToolCall)]
    assert calls[0].name == "fs.read_text" and calls[0].args == {"path": str(jd)}


async def test_low_confidence_asks_to_confirm(fake_llm, gateway_factory, fake_resume_tools):
    fake_llm.handler = scripted([{"intent": "match_resume", "confidence": 0.4}], "Sure.")
    gw = gateway_factory()
    graph = orchestrator(gw)
    out, events = await turn(graph, gw, "t4", "hmm, what about this posting?")
    (q,) = [e for e in events if isinstance(e, ApprovalNeeded)]
    assert "(yes/no)" in q.payload["question"]
    out, _ = await turn(graph, gw, "t4", resume="no")
    assert out.status == "ok" and out.final == "Sure."  # fell back to general chat


async def test_gives_up_after_max_rounds(fake_llm, gateway_factory, fake_resume_tools):
    fake_llm.handler = scripted([{"intent": "match_resume", "confidence": 0.9}])
    gw = gateway_factory()
    graph = orchestrator(gw)
    out, _ = await turn(graph, gw, "t5", "pick a resume")
    for _ in range(3):
        assert out.status == "interrupted"
        out, _ = await turn(graph, gw, "t5", resume="dunno")  # too short to be a JD
    assert out.status == "ok" and out.final.startswith("I still don't have")


async def test_keyword_hint_routes_even_if_model_says_chat(
    fake_llm, gateway_factory, fake_resume_tools
):
    fake_llm.handler = scripted([{"intent": "general_chat", "confidence": 0.9}])
    gw = gateway_factory()
    out, _ = await turn(orchestrator(gw), gw, "t6", f"which resume for this JD? {JD}")
    assert out.status == "ok" and "Best match" in out.final


def test_follow_up_now_uses_the_last_person_in_this_chat():
    """Regression: 'Can we follow up now?' lost who 'we' were emailing and ran the inbox check."""
    from app.agents.outreach.schemas import OutreachInput
    from app.orchestrator.nodes import Nodes, recent_context
    from tests.conftest import make_settings

    registry = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    nodes = Nodes(make_settings(), None, registry)
    spec = registry.get("outreach")
    recent = {"outreach": {"contact_id": 972, "name": "Vishwajeet Hogale", "company": "Test Co"}}
    assert recent_context(recent).startswith("Earlier in this chat: we emailed Vishwajeet Hogale")

    current: dict = {}
    nodes._carry_over(spec, current, recent)
    assert current == {"contact_id": 972}
    named = {"contact": "Ada Lovelace"}
    nodes._carry_over(spec, named, recent)  # a new person this turn wins
    assert "contact_id" not in named

    extra = OutreachInput.model_fields["now"].json_schema_extra
    assert nodes._fill("pattern", extra, {}, ["Can we follow up now ?"]) is True
    assert nodes._fill("pattern", extra, {}, ["follow up with Ada"]) is None
