"""Convert LangGraph v2 stream parts into agent-os events.

This is the only module that knows LangGraph's stream shapes. Graphs are streamed with
  stream_mode=["updates", "messages", "custom", "tasks"], subgraphs=True, version="v2"
so every part is a dict {"type", "ns", "data"}.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import AIMessageChunk
from pydantic import ValidationError

from app.llm.gateway import STRUCTURED_TAG
from app.llm.thinking import REASONING_KEY, ThinkStreamParser
from app.streaming.events import (
    ApprovalNeeded,
    Event,
    EventAdapter,
    StageEnd,
    StageStart,
    Thinking,
    Token,
    ToolCall,
    ToolResult,
)

log = logging.getLogger(__name__)

STREAM_MODES = ["updates", "messages", "custom", "tasks"]


class StreamAdapter:
    def __init__(self, run_id: str, root_agent: str) -> None:
        self.run_id = run_id
        self.root_agent = root_agent
        self._parsers: dict[str, ThinkStreamParser] = {}
        self._task_started: dict[str, float] = {}
        self.final_text: dict[str, str] = {}  # message_id -> answer text at the root level
        self.interrupted = False
        self._seen_interrupts: set[str] = set()

    def agent_of(self, ns: tuple[str, ...]) -> str:
        """Namespace segments look like 'node_name:task_id'; the innermost names the agent."""
        if not ns:
            return self.root_agent
        return ns[-1].split(":", 1)[0]

    def convert(self, part: dict[str, Any]) -> list[Event]:
        kind, ns, data = part.get("type"), tuple(part.get("ns") or ()), part.get("data")
        agent = self.agent_of(ns)
        try:
            if kind == "messages":
                return self._messages(agent, ns, data)
            if kind == "tasks":
                return self._tasks(agent, data)
            if kind == "custom":
                return self._custom(agent, data)
            if kind == "updates":
                return self._updates(agent, data)
        except Exception:  # an adapter bug must never kill a run
            log.exception("could not convert %s part", kind)
        return []

    # ----- per mode ------------------------------------------------------------------------

    def _messages(self, agent: str, ns: tuple[str, ...], data: Any) -> list[Event]:
        message, meta = data
        # Only streamed LLM chunks. LangGraph also replays whole messages that nodes write to
        # state (e.g. the final answer appended to history); those are not new tokens.
        if not isinstance(message, AIMessageChunk):
            return []
        node = meta.get("langgraph_node")
        structured = STRUCTURED_TAG in (meta.get("tags") or [])
        mid = message.id
        base = {"run_id": self.run_id, "agent": agent, "node": node, "message_id": mid}
        out: list[Event] = []
        if reasoning := message.additional_kwargs.get(REASONING_KEY):
            out.append(Thinking(text=reasoning, **base))
        content = message.content if isinstance(message.content, str) else ""
        if content:
            parser = self._parsers.setdefault(mid or "", ThinkStreamParser())
            for piece_kind, text in parser.feed(content):
                if piece_kind == "thinking":
                    out.append(Thinking(text=text, **base))
                elif not structured:
                    out.append(Token(text=text, **base))
                    if not ns:
                        self.final_text[mid or ""] = self.final_text.get(mid or "", "") + text
        return out

    def _tasks(self, agent: str, data: dict[str, Any]) -> list[Event]:
        name, task_id = data.get("name", ""), data.get("id", "")
        if name.startswith("__"):
            return []
        base = {"run_id": self.run_id, "agent": agent, "node": name, "task_id": task_id}
        if "triggers" in data:  # task start payload
            self._task_started[task_id] = time.monotonic()
            return [StageStart(**base)]
        started = self._task_started.pop(task_id, None)
        duration = int((time.monotonic() - started) * 1000) if started else None
        error = data.get("error")
        return [StageEnd(duration_ms=duration, error=str(error) if error else None, **base)]

    def _custom(self, agent: str, data: Any) -> list[Event]:
        """Nodes and tools write dicts with a `type` matching an event; we fill the envelope."""
        if not isinstance(data, dict) or "type" not in data:
            return []
        payload = {"run_id": self.run_id, "agent": agent, **data}
        try:
            return [EventAdapter.validate_python(payload)]
        except ValidationError:
            log.warning("ignoring malformed custom event of type %r", data.get("type"))
            return []

    def _updates(self, agent: str, data: dict[str, Any]) -> list[Event]:
        out: list[Event] = []
        for intr in data.get("__interrupt__", ()) or ():
            self.interrupted = True
            iid = getattr(intr, "id", None)
            if iid is not None:
                if iid in self._seen_interrupts:
                    continue  # the same interrupt surfaces from the subgraph and the root
                self._seen_interrupts.add(iid)
            value = getattr(intr, "value", intr)
            payload = value if isinstance(value, dict) else {"question": str(value)}
            out.append(
                ApprovalNeeded(
                    run_id=self.run_id,
                    agent=agent,
                    interrupt_id=getattr(intr, "id", None),
                    kind=str(payload.get("kind", "question")),
                    payload=payload,
                )
            )
        return out

    def flush(self) -> list[Event]:
        out: list[Event] = []
        for mid, parser in self._parsers.items():
            for piece_kind, text in parser.flush():
                cls = Thinking if piece_kind == "thinking" else Token
                out.append(
                    cls(run_id=self.run_id, agent=self.root_agent, text=text, message_id=mid)
                )
        self._parsers.clear()
        return out


def tool_call_event(run_id: str, agent: str, node: str | None, call: dict) -> ToolCall:
    return ToolCall(
        run_id=run_id,
        agent=agent,
        node=node,
        tool_call_id=call.get("id") or "",
        name=call.get("name") or "",
        args=call.get("args") or {},
    )


def tool_result_event(
    run_id: str, agent: str, node: str | None, call_id: str, name: str, output: str, error: bool
) -> ToolResult:
    return ToolResult(
        run_id=run_id,
        agent=agent,
        node=node,
        tool_call_id=call_id,
        name=name,
        output=output[:2000],
        is_error=error,
    )
