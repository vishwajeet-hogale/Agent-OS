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
from app.registry.approvals import APPROVAL_KINDS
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
    result: dict | None = None  # an agent graph's `result` state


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
    approvals: Any = None,
    graph_name: str | None = None,
    summarize: Any = None,
    chat_store: Any = None,
) -> RunOutcome:
    """Stream one run. `summarize(result)` turns an agent graph's `result` into the final text.
    With a `chat_store`, a finished chat turn is saved to long-term chat memory."""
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
        await _safe(
            runs.start(
                run_id=run_id,
                thread_id=thread_id,
                intent=intent,
                trigger=trigger,
                request=request_text(graph_input, resume),
            )
        )

    async def emit(event: Event) -> None:
        if isinstance(event, ApprovalNeeded):
            if approvals is not None and event.kind in APPROVAL_KINDS:
                try:
                    event.payload["approval_id"] = await approvals.record(
                        thread_id=thread_id,
                        run_id=run_id,
                        graph=graph_name or root_agent,
                        agent=event.agent,
                        kind=event.kind,
                        interrupt_id=event.interrupt_id,
                        payload=event.payload,
                    )
                except Exception:
                    log.exception("could not record approval")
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
    result = None
    values: dict[str, Any] = {}
    if status == "ok" and getattr(graph, "checkpointer", None) is not None:
        try:
            values = (await graph.aget_state(config)).values
            final = values.get("final") or final
            result = values.get("result")
            if summarize is not None and result and not values.get("final"):
                final = summarize(result)
        except Exception:
            log.exception("could not read final state")
    duration = int((time.monotonic() - started) * 1000)
    await sink.handle(
        RunDone(run_id=run_id, agent=root_agent, status=status, final=final, duration_ms=duration)
    )
    trace_id = lf.trace_id_of(callbacks)
    if runs:
        summary = (final or error or "")[:500] or None
        await _safe(runs.finish(run_id, status=status, summary=summary, trace_id=trace_id))
    if chat_store is not None and trigger == "chat" and status == "ok" and final:
        user = turn_request(values, graph_input, resume)
        if user:
            intents = [i.get("intent") for i in values.get("intents") or [] if i.get("intent")]
            await _safe(
                chat_store.record_turn(
                    thread_id=thread_id, run_id=run_id, user=user, assistant=final, intents=intents
                )
            )
    lf.flush()
    return RunOutcome(run_id, thread_id, status, final, interrupts, error, trace_id, result)


def request_text(graph_input: Any, resume: Any) -> str | None:
    """The user's words for this run: the chat message, or a typed answer to a question."""
    if isinstance(resume, str):
        return resume
    if isinstance(graph_input, dict):
        msgs = graph_input.get("messages") or []
        if msgs and isinstance(getattr(msgs[-1], "content", None), str):
            return msgs[-1].content
    return None


def turn_request(values: dict[str, Any], graph_input: Any, resume: Any) -> str | None:
    """The whole user side of a finished turn: the message plus answers to follow-up questions."""
    request = values.get("request") or request_text(graph_input, resume)
    if not request:
        return None
    answers = [a for a in values.get("answers") or [] if isinstance(a, str) and a.strip()]
    return "\n".join([request, *answers])


async def _safe(coro: Any) -> None:
    """Bookkeeping must not break a run."""
    try:
        await coro
    except Exception:
        log.exception("run bookkeeping failed")
