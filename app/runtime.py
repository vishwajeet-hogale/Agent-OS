"""Run a graph: stream it, convert parts to events, feed sinks, record the run, trace it."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command

from app.config import Settings
from app.db.session import RunsRepo
from app.observability import langfuse as lf
from app.streaming.adapter import STREAM_MODES, StreamAdapter
from app.streaming.events import ApprovalNeeded, Error, Event, RunDone
from app.streaming.sinks import Sink

log = logging.getLogger(__name__)


@dataclass
class RunOutcome:
    run_id: str
    thread_id: str
    status: str  # ok | error | interrupted
    final: str | None
    interrupts: list[ApprovalNeeded] = field(default_factory=list)
    error: str | None = None
    trace_id: str | None = None


def new_id() -> str:
    return uuid.uuid4().hex


async def run_graph(
    graph: Any,
    graph_input: Any,
    *,
    settings: Settings,
    sink: Sink,
    thread_id: str,
    root_agent: str,
    intent: str,
    trigger: str = "chat",
    runs: RunsRepo | None = None,
    resume: Any = None,
    agents: list[str] | None = None,
) -> RunOutcome:
    run_id = new_id()
    callbacks = lf.run_callbacks()
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "callbacks": callbacks,
        "metadata": lf.trace_metadata(
            settings, thread_id=thread_id, intent=intent, agents=agents or [root_agent]
        ),
        "run_name": intent,
    }
    adapter = StreamAdapter(run_id, root_agent)
    interrupts: list[ApprovalNeeded] = []
    started = time.monotonic()
    status, error = "ok", None

    if runs:
        await _safe(runs.start(run_id=run_id, thread_id=thread_id, intent=intent, trigger=trigger))

    async def emit(event: Event) -> None:
        if isinstance(event, ApprovalNeeded):
            interrupts.append(event)
        await sink.handle(event)

    payload = Command(resume=resume) if resume is not None else graph_input
    try:
        async for part in graph.astream(
            payload, config, stream_mode=STREAM_MODES, subgraphs=True, version="v2"
        ):
            for event in adapter.convert(part):
                await emit(event)
        for event in adapter.flush():
            await emit(event)
        if interrupts:
            status = "interrupted"
    except Exception as e:  # surface every failure as an event, never a raw traceback in the UI
        log.exception("run %s failed", run_id)
        status, error = "error", f"{e.__class__.__name__}: {e}"
        await sink.handle(Error(run_id=run_id, agent=root_agent, message=error))

    final = "".join(adapter.final_text.values()) or None
    duration = int((time.monotonic() - started) * 1000)
    await sink.handle(
        RunDone(run_id=run_id, agent=root_agent, status=status, final=final, duration_ms=duration)
    )
    trace_id = lf.trace_id_of(callbacks)
    if runs:
        summary = (final or error or "")[:500] or None
        await _safe(runs.finish(run_id, status=status, summary=summary, trace_id=trace_id))
    lf.flush()
    return RunOutcome(run_id, thread_id, status, final, interrupts, error, trace_id)


async def _safe(coro: Any) -> None:
    """Bookkeeping must not break a run."""
    try:
        await coro
    except Exception:
        log.exception("run bookkeeping failed")
