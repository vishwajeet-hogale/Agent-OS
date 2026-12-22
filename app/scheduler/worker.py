"""`agent-os worker`: APScheduler (asyncio) running the jobs in config `schedule`.

- Cron times are local. Jobs never overlap (max_instances=1) and runs that pile up coalesce.
- On start, every job whose last scheduled time passed without a successful run is run once
  (the laptop was asleep or off), then the normal schedule continues.
- A job skipped because the model runtime or Postgres was down is retried once after
  `RETRY_MINUTES`.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from datetime import datetime, timedelta

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from rich.markup import escape

from app.bootstrap import AppServices
from app.scheduler.jobs import job_names, missed_jobs, run_job

log = logging.getLogger(__name__)
RETRY_MINUTES = 30


class Worker:
    def __init__(self, app: AppServices, *, echo=print) -> None:
        self.app = app
        self.echo = echo
        self.scheduler = AsyncIOScheduler()
        self.lock = asyncio.Lock()  # one job at a time: a small laptop, one local model

    async def run_one(self, name: str, *, retry: bool = True) -> None:
        async with self.lock:
            self.echo(f"{datetime.now():%H:%M} ▶ {name}")
            try:
                out = await run_job(self.app, name)
            except Exception as e:  # a job failure must not kill the worker
                log.exception("job %s crashed", name)
                self.echo(f"{datetime.now():%H:%M} ✗ {name}: {e.__class__.__name__}")
                return
        self.echo(
            f"{datetime.now():%H:%M} {'✓' if out.status in ('ok', 'interrupted') else '✗'} "
            f"{name} \\[{out.status}] {escape(out.summary)}"
        )
        if out.status == "missed" and retry:
            when = datetime.now() + timedelta(minutes=RETRY_MINUTES)
            self.scheduler.add_job(
                self.run_one,
                DateTrigger(when),
                args=[name],
                kwargs={"retry": False},
                id=f"retry-{name}",
                replace_existing=True,
            )
            self.echo(f"  retrying {name} at {when:%H:%M}")

    def schedule(self) -> list[str]:
        names = job_names(self.app)
        for name in names:
            self.scheduler.add_job(
                self.run_one,
                CronTrigger.from_crontab(self.app.settings.schedule[name]),
                args=[name],
                id=name,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=3600,
                replace_existing=True,
            )
        return names

    async def serve(self) -> None:
        names = self.schedule()
        self.scheduler.start()
        for job in self.scheduler.get_jobs():
            self.echo(f"scheduled {job.id}: next {job.next_run_time:%a %d %b %H:%M}")
        for name in await missed_jobs(self.app):
            self.echo(f"catching up missed {name}")
            await self.run_one(name)
        if not names:
            self.echo("no jobs configured")
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        self.scheduler.shutdown(wait=False)
