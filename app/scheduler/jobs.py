"""Scheduled jobs. Safety rule: scheduled runs never take external actions by themselves.

A job is an agent whose manifest trigger is `schedule` or `both` (run with empty input), or a
built-in (`db_backup`; `chat_memory`, which summarizes idle chat sessions and embeds anything
stored without an embedding). Every job:
- checks the model runtime (`gateway.healthy()`) and Postgres first; if either is down, it
  records a `missed` run (the worker retries later, and catches up on restart),
- writes a runs row (trigger=schedule) with a one-line summary for the chat start-up notice,
- logs its events to logs/jobs/<job>-<time>.jsonl.

After the inbox watcher, each due follow-up starts an outreach run that stops at my approval
(it shows up in `agent-os approvals`); nothing is sent until I approve.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import text

from app.bootstrap import AppServices
from app.config import ROOT, Secrets, Settings
from app.runtime import new_id, run_graph
from app.streaming.sinks import JsonlSink

log = logging.getLogger(__name__)

BUILTIN_JOBS = ("db_backup", "chat_memory", "resume_index")


@dataclass
class JobOutcome:
    name: str
    status: str  # ok | error | missed | interrupted
    summary: str
    queued: list[str] = field(default_factory=list)  # thread ids paused at an approval


def job_names(app: AppServices) -> list[str]:
    agents = [
        n for n, s in app.registry.specs.items() if s.manifest.trigger in ("schedule", "both")
    ]
    return [n for n in app.settings.schedule if n in agents or n in BUILTIN_JOBS]


async def record(app: AppServices, name: str, status: str, summary: str) -> None:
    """A runs row for a job that did not go through run_graph (missed, backup)."""
    runs = app.persistence.runs
    if runs is None:
        return
    rid = new_id()
    await runs.start(run_id=rid, thread_id=f"job-{name}", intent=name, trigger="schedule")
    await runs.finish(rid, status=status, summary=summary[:500], trace_id=None)


async def preflight(app: AppServices) -> str | None:
    """Why the job cannot run now, or None."""
    if app.persistence.engine is None or app.persistence.runs is None:
        return "Postgres is unreachable"
    h = await app.gateway.healthy()
    if not h.ok:
        return f"model runtime unhealthy: {h.detail}"
    return None


async def run_job(app: AppServices, name: str) -> JobOutcome:
    if name in BUILTIN_JOBS:
        return await _builtin(app, name)
    reason = await preflight(app)
    if reason:
        await record(app, name, "missed", reason)
        return JobOutcome(name, "missed", reason)
    from app.graphs import build_named_graph
    from app.registry.approvals import Approvals

    spec = app.registry.get(name)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logs = ROOT / "logs" / "jobs"
    logs.mkdir(parents=True, exist_ok=True)
    approvals = Approvals(app.persistence.engine)
    graph = build_named_graph(name, app)
    with JsonlSink(logs / f"{name}-{stamp}.jsonl") as sink:
        out = await run_graph(
            graph,
            {"input": {}},
            settings=app.settings,
            sink=sink,
            thread_id=f"job-{name}-{stamp}",
            root_agent=name,
            intent=name,
            trigger="schedule",
            runs=app.persistence.runs,
            approvals=approvals,
            graph_name=name,
            summarize=spec.summarize,
        )
    outcome = JobOutcome(name, out.status, out.final or out.error or "")
    if name == "inbox_watcher" and out.status == "ok" and out.result:
        outcome.queued = await queue_follow_ups(app, out.result, approvals)
        if outcome.queued:
            outcome.summary += f" Queued {len(outcome.queued)} follow-up draft(s) for approval."
    return outcome


async def queue_follow_ups(app: AppServices, result: dict, approvals: Any) -> list[str]:
    """Start an outreach run per due follow-up; each pauses at the approval step."""
    from app.graphs import build_named_graph

    engine = app.persistence.engine
    assert engine is not None
    graph = build_named_graph("outreach", app)
    spec = app.registry.get("outreach")
    queued = []
    for item in result.get("due") or []:
        cid = item["contact_id"]
        async with engine.connect() as conn:
            pending = (
                await conn.execute(
                    text("SELECT 1 FROM approvals WHERE status = 'pending' AND thread_id LIKE :t"),
                    {"t": f"followup-{cid}-%"},
                )
            ).first()
        if pending:
            continue  # already waiting for me
        thread = f"followup-{cid}-{datetime.now():%Y%m%d}"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        with JsonlSink(ROOT / "logs" / "jobs" / f"outreach-{cid}-{stamp}.jsonl") as sink:
            out = await run_graph(
                graph,
                {"input": {"contact_id": cid, "scheduled": True}},
                settings=app.settings,
                sink=sink,
                thread_id=thread,
                root_agent="outreach",
                intent="follow_up",
                trigger="schedule",
                runs=app.persistence.runs,
                approvals=approvals,
                graph_name="outreach",
                summarize=spec.summarize,
            )
        if out.status == "interrupted":
            queued.append(thread)
    return queued


async def _builtin(app: AppServices, name: str) -> JobOutcome:
    if name == "db_backup":
        code, msg = await asyncio.to_thread(backup_db, app.settings, app.secrets)
        status = "ok" if code == 0 else "error"
        await record(app, name, status, msg)
        return JobOutcome(name, status, msg)
    if name == "chat_memory":
        return await chat_memory_job(app)
    if name == "resume_index":
        return await resume_index_job(app)
    raise KeyError(name)


async def resume_index_job(app: AppServices) -> JobOutcome:
    """Re-index new or changed resumes (local database only; no external action)."""
    from app.tools.vectors import index_resumes

    reason = await preflight(app)
    if reason:
        await record(app, "resume_index", "missed", reason)
        return JobOutcome("resume_index", "missed", reason)
    try:
        out = await index_resumes()
    except Exception as e:
        msg = f"resume index failed: {e.__class__.__name__}: {e}"
        await record(app, "resume_index", "error", msg)
        return JobOutcome("resume_index", "error", msg)
    msg = (
        f"Resumes: {len(out['added'])} new, {len(out['updated'])} changed, "
        f"{len(out['removed'])} removed, {out['unchanged']} unchanged."
    )
    await record(app, "resume_index", "ok", msg)
    return JobOutcome("resume_index", "ok", msg)


async def chat_memory_job(app: AppServices) -> JobOutcome:
    from app.memory.chat_store import ChatStore
    from app.memory.sessions import summarize_sessions
    from app.observability import langfuse as lf

    reason = await preflight(app)
    if reason:
        await record(app, "chat_memory", "missed", reason)
        return JobOutcome("chat_memory", "missed", reason)
    store = ChatStore(app.persistence.engine, app.embedder, app.settings)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    callbacks = lf.run_callbacks()
    config = {
        "callbacks": callbacks,
        "metadata": lf.trace_metadata(
            app.settings, thread_id=f"job-chat_memory-{stamp}", intent="chat_memory", agents=[]
        ),
        "run_name": "chat_memory",
    }
    try:
        out = await summarize_sessions(store, app.gateway, config=config)
    except Exception as e:
        msg = f"chat memory failed: {e.__class__.__name__}: {e}"
        await record(app, "chat_memory", "error", msg)
        return JobOutcome("chat_memory", "error", msg)
    finally:
        lf.flush()
    msg = (
        f"Summarized {len(out['summarized'])} chat session(s), embedded {out['embedded']} "
        f"row(s)" + (f"; {len(out['failed'])} failed" if out["failed"] else "") + "."
    )
    status = "ok" if not out["failed"] or out["summarized"] else "error"
    await record(app, "chat_memory", status, msg)
    return JobOutcome("chat_memory", status, msg)


def backup_db(s: Settings, secrets: Secrets) -> tuple[int, str]:
    """pg_dump via the compose service into db.backup_dir; keeps the newest db.backup_keep."""
    out_dir = s.db.backup_dir if s.db.backup_dir.is_absolute() else ROOT / s.db.backup_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"agentos-{datetime.now():%Y%m%d-%H%M%S}.dump"
    user = secrets.postgres_user or "agent"
    dbname = secrets.postgres_db or "agentos"
    cmd = ["docker", "compose", "exec", "-T", "db", "pg_dump", "-U", user, "-d", dbname, "-Fc"]
    with target.open("wb") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        target.unlink(missing_ok=True)
        return proc.returncode, "backup failed: " + proc.stderr.decode(errors="replace")[:300]
    backups = sorted(out_dir.glob("agentos-*.dump"))
    for old in backups[: max(0, len(backups) - s.db.backup_keep)]:
        old.unlink()
    return 0, f"backup written: {target.name} ({target.stat().st_size // 1024} KB)"


# ----- catch-up ------------------------------------------------------------------------------


def last_fire_before(cron: str, now: datetime) -> datetime | None:
    """The most recent time `cron` should have fired at or before `now` (local time)."""
    from apscheduler.triggers.cron import CronTrigger

    trig = CronTrigger.from_crontab(cron)
    start = now - timedelta(days=8)
    prev, t = None, trig.get_next_fire_time(None, start)
    while t is not None and t <= now:
        prev = t
        t = trig.get_next_fire_time(t, t + timedelta(seconds=1))
    return prev


async def last_success(app: AppServices, name: str) -> datetime | None:
    engine = app.persistence.engine
    if engine is None:
        return None
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT max(started_at) FROM runs WHERE trigger = 'schedule' "
                    "AND intent = :n AND status IN ('ok', 'interrupted')"
                ),
                {"n": name},
            )
        ).scalar_one_or_none()


async def missed_jobs(app: AppServices, now: datetime | None = None) -> list[str]:
    """Jobs whose latest scheduled time passed without a successful run (e.g. laptop asleep)."""
    now = now or datetime.now().astimezone()
    out = []
    for name in job_names(app):
        due = last_fire_before(app.settings.schedule[name], now)
        if due is None:
            continue
        done = await last_success(app, name)
        if done is None or done < due.astimezone(UTC):
            out.append(name)
    return out


def jobs_log_path() -> Path:
    return ROOT / "logs" / "jobs"
