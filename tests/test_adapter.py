from langchain_core.messages import AIMessageChunk
from langgraph.types import Interrupt

from app.llm.gateway import STRUCTURED_TAG
from app.streaming.adapter import StreamAdapter
from app.streaming.events import (
    ApprovalNeeded,
    Progress,
    StageEnd,
    StageStart,
    Thinking,
    Token,
)


def msg(content="", reasoning=None, mid="m1", tags=None, node="chat", ns=()):
    kwargs = {"reasoning_content": reasoning} if reasoning else {}
    meta = {"langgraph_node": node, "tags": tags or []}
    return {
        "type": "messages",
        "ns": ns,
        "data": (AIMessageChunk(content=content, id=mid, additional_kwargs=kwargs), meta),
    }


def test_tokens_and_separate_reasoning():
    a = StreamAdapter("r1", "echo")
    events = a.convert(msg(reasoning="hm")) + a.convert(msg(content="Hi"))
    assert [type(e) for e in events] == [Thinking, Token]
    assert events[1].text == "Hi" and events[1].agent == "echo" and events[1].node == "chat"
    assert a.final_text == {"m1": "Hi"}


def test_inline_think_split_into_events():
    a = StreamAdapter("r1", "echo")
    events = a.convert(msg("<think>plan</think>")) + a.convert(msg("Answer")) + a.flush()
    assert [(type(e).__name__, e.text) for e in events] == [
        ("Thinking", "plan"),
        ("Token", "Answer"),
    ]


def test_structured_calls_do_not_emit_tokens():
    a = StreamAdapter("r1", "orchestrator")
    events = a.convert(msg('{"x": 1}', tags=[STRUCTURED_TAG], reasoning="why"))
    assert [type(e) for e in events] == [Thinking]


def test_agent_from_subgraph_namespace():
    a = StreamAdapter("r1", "orchestrator")
    (ev,) = a.convert(msg("hi", ns=("dispatch:abc", "resume_matcher:def")))
    assert ev.agent == "resume_matcher"
    assert a.final_text == {}  # sub-agent tokens are not the root answer


def test_tasks_become_stages():
    a = StreamAdapter("r1", "echo")
    start = a.convert(
        {
            "type": "tasks",
            "ns": (),
            "data": {"id": "t1", "name": "chat", "input": {}, "triggers": []},
        }
    )
    end = a.convert(
        {
            "type": "tasks",
            "ns": (),
            "data": {"id": "t1", "name": "chat", "error": None, "interrupts": [], "result": {}},
        }
    )
    assert isinstance(start[0], StageStart) and start[0].node == "chat"
    assert isinstance(end[0], StageEnd) and end[0].duration_ms is not None


def test_internal_tasks_ignored():
    a = StreamAdapter("r1", "echo")
    part = {"type": "tasks", "ns": (), "data": {"id": "t", "name": "__start__", "triggers": []}}
    assert a.convert(part) == []


def test_custom_progress_event():
    a = StreamAdapter("r1", "echo")
    (ev,) = a.convert({"type": "custom", "ns": (), "data": {"type": "progress", "message": "x"}})
    assert isinstance(ev, Progress) and ev.run_id == "r1"


def test_malformed_custom_ignored():
    a = StreamAdapter("r1", "echo")
    assert a.convert({"type": "custom", "ns": (), "data": {"type": "progress"}}) == []
    assert a.convert({"type": "custom", "ns": (), "data": "text"}) == []


def test_interrupt_becomes_approval_needed():
    a = StreamAdapter("r1", "outreach")
    intr = Interrupt(value={"kind": "send_email", "draft": "..."}, id="i1")
    (ev,) = a.convert({"type": "updates", "ns": (), "data": {"__interrupt__": (intr,)}})
    assert isinstance(ev, ApprovalNeeded)
    assert ev.kind == "send_email" and ev.interrupt_id == "i1"
    assert a.interrupted
