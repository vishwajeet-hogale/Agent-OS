"""Event types every interface consumes. Only app/streaming knows LangGraph stream shapes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter


def _now() -> datetime:
    return datetime.now(UTC)


class _Event(BaseModel):
    run_id: str
    agent: str  # from the subgraph namespace; the root graph's name at top level
    node: str | None = None
    ts: datetime = Field(default_factory=_now)


class StageStart(_Event):
    type: Literal["stage_start"] = "stage_start"
    task_id: str


class StageEnd(_Event):
    type: Literal["stage_end"] = "stage_end"
    task_id: str
    duration_ms: int | None = None
    error: str | None = None


class Token(_Event):
    type: Literal["token"] = "token"
    text: str
    message_id: str | None = None


class Thinking(_Event):
    type: Literal["thinking"] = "thinking"
    text: str
    message_id: str | None = None


class ToolCall(_Event):
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(_Event):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str | None = None
    output: str = ""
    is_error: bool = False


class ApprovalNeeded(_Event):
    type: Literal["approval_needed"] = "approval_needed"
    interrupt_id: str | None = None
    kind: str = "question"
    payload: dict[str, Any] = Field(default_factory=dict)


class Progress(_Event):
    type: Literal["progress"] = "progress"
    message: str
    pct: float | None = None


class Error(_Event):
    type: Literal["error"] = "error"
    message: str
    recoverable: bool = False


class RunDone(_Event):
    type: Literal["run_done"] = "run_done"
    status: Literal["ok", "error", "interrupted"]
    final: str | None = None
    duration_ms: int | None = None


Event = Annotated[
    StageStart
    | StageEnd
    | Token
    | Thinking
    | ToolCall
    | ToolResult
    | ApprovalNeeded
    | Progress
    | Error
    | RunDone,
    Field(discriminator="type"),
]
EventAdapter: TypeAdapter[Event] = TypeAdapter(Event)
