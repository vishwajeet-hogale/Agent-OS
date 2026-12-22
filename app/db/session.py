"""Database access: async SQLAlchemy engine, the runs repository, and LangGraph persistence."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.config import Secrets, Settings, database_url, libpq_url
from app.db.models import Run

log = logging.getLogger(__name__)


def make_engine(settings: Settings, secrets: Secrets) -> AsyncEngine:
    return create_async_engine(database_url(settings, secrets), pool_pre_ping=True, pool_size=5)


async def db_reachable(
    settings: Settings, secrets: Secrets, connect_timeout: float = 3
) -> str | None:
    """None if Postgres answers, else a short reason (never includes the password)."""
    try:
        conn = await psycopg.AsyncConnection.connect(
            libpq_url(database_url(settings, secrets)), connect_timeout=connect_timeout
        )
        await conn.close()
        return None
    except psycopg.OperationalError as e:
        msg = str(e).splitlines()[0] if str(e) else e.__class__.__name__
        return msg[:200]


class RunsRepo:
    def __init__(self, engine: AsyncEngine) -> None:
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    async def start(
        self,
        *,
        run_id: str,
        thread_id: str,
        intent: str | None,
        trigger: str,
        request: str | None = None,
    ):
        async with self._session() as s, s.begin():
            s.add(
                Run(
                    run_id=run_id,
                    thread_id=thread_id,
                    intent=intent,
                    trigger=trigger,
                    status="running",
                    request=request[:2000] if request else None,
                )
            )

    async def finish(
        self, run_id: str, *, status: str, summary: str | None, trace_id: str | None
    ) -> None:
        async with self._session() as s, s.begin():
            await s.execute(
                update(Run)
                .where(Run.run_id == run_id)
                .values(
                    status=status,
                    summary=summary,
                    langfuse_trace_id=trace_id,
                    ended_at=datetime.now(UTC),
                )
            )


@dataclass
class Persistence:
    checkpointer: BaseCheckpointSaver
    runs: RunsRepo | None
    durable: bool  # False when Postgres was unreachable and we fell back to memory
    reason: str | None = None
    engine: AsyncEngine | None = None


@asynccontextmanager
async def open_persistence(
    settings: Settings, secrets: Secrets, *, require_db: bool = False
) -> AsyncIterator[Persistence]:
    """Postgres checkpointer + runs repo; falls back to memory (with a reason) unless required."""
    reason = await db_reachable(settings, secrets)
    if reason is not None:
        if require_db:
            raise RuntimeError(f"Postgres unreachable: {reason}")
        log.warning("Postgres unreachable, using in-memory checkpoints: %s", reason)
        yield Persistence(InMemorySaver(), None, durable=False, reason=reason)
        return
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    engine = make_engine(settings, secrets)
    try:
        async with AsyncPostgresSaver.from_conn_string(
            libpq_url(database_url(settings, secrets))
        ) as saver:
            yield Persistence(saver, RunsRepo(engine), durable=True, engine=engine)
    finally:
        await engine.dispose()


async def setup_langgraph_tables(settings: Settings, secrets: Secrets) -> None:
    """Create LangGraph's checkpointer and store tables (idempotent)."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres.aio import AsyncPostgresStore

    url = libpq_url(database_url(settings, secrets))
    async with AsyncPostgresSaver.from_conn_string(url) as saver:
        await saver.setup()
    async with AsyncPostgresStore.from_conn_string(url) as store:
        await store.setup()
