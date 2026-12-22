"""Shared fixtures: settings that never touch the real .env, and a fake OpenAI-compatible server."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from app.config import Settings
from app.llm.gateway import Gateway

BASE = "http://llm.test/v1"


def make_settings(**overrides: Any) -> Settings:
    llm = {
        "active": "test",
        "profiles": {
            "test": {
                "base_url": BASE,
                "model": "m",
                "thinking_control": overrides.pop("thinking_control", "reasoning_effort"),
                "structured_output": overrides.pop("structured_output", "validate_retry"),
            }
        },
        "retries": 2,
    }
    thinking = {
        "enabled": True,
        "max_thinking_tokens": overrides.pop("max_thinking_tokens", 1000),
        "per_node": {"chat": True, "router": False},
    }
    return Settings(llm=llm, thinking=thinking, **overrides)  # type: ignore[arg-type]


def chunk(delta: dict, finish: str | None = None) -> dict:
    return {
        "id": "cmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def sse(chunks: list[dict]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (body + "data: [DONE]\n\n").encode()


def stream_reply(content: str = "", reasoning: str = "", field: str = "reasoning") -> bytes:
    """A streamed reply: reasoning in a separate field (char by char), then content in chunks."""
    chunks = [chunk({"role": "assistant", "content": ""})]
    chunks += [chunk({"content": "", field: r}) for r in reasoning]
    step = 3
    chunks += [chunk({"content": content[i : i + step]}) for i in range(0, len(content), step)]
    chunks.append(chunk({}, finish="stop"))
    return sse(chunks)


def json_reply(message: dict) -> dict:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}
        ],
    }


class FakeLLM:
    """Records requests; `handler(body) -> bytes (SSE) | dict (JSON) | (status, dict)`."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.handler: Callable[[dict], Any] = lambda body: stream_reply("hello")
        self.models = ["m"]

    def transport(self) -> httpx2.MockTransport:
        async def handle(request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/models"):
                return httpx2.Response(200, json={"data": [{"id": m} for m in self.models]})
            body = json.loads(request.content)
            self.requests.append(body)
            out = self.handler(body)
            if isinstance(out, bytes):
                return httpx2.Response(
                    200, content=out, headers={"content-type": "text/event-stream"}
                )
            if isinstance(out, tuple):
                return httpx2.Response(out[0], json=out[1])
            return httpx2.Response(200, json=out)

        return httpx2.MockTransport(handle)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def gateway_factory(fake_llm: FakeLLM):
    def make(**overrides: Any) -> Gateway:
        client = httpx2.AsyncClient(transport=fake_llm.transport())
        return Gateway(make_settings(**overrides), cache_path=None, http_client=client)

    return make


# ----- Postgres integration fixtures (separate test database; skipped if Postgres is down) -----

import hashlib  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import psycopg  # noqa: E402
from sqlalchemy import text as sql_text  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from app.config import database_url, get_secrets, get_settings, libpq_url  # noqa: E402

TEST_DB = "agentos_test"


@pytest.fixture(scope="session")
def pg_test_url() -> str:
    url = database_url(get_settings(), get_secrets())
    admin = libpq_url(url)
    try:
        with psycopg.connect(admin, connect_timeout=2, autocommit=True) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)
            ).fetchone()
            if not exists:
                conn.execute(f"CREATE DATABASE {TEST_DB}")
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    return url.rpartition("/")[0] + "/" + TEST_DB


@pytest.fixture
async def pg_engine(pg_test_url):
    from app.db.models import Base

    engine = create_async_engine(pg_test_url)
    async with engine.begin() as conn:
        await conn.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


class FakeEmbedder:
    """Deterministic bag-of-words embeddings: similar words -> similar vectors."""

    dim = 768

    async def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    async def embed_query(self, text):
        return self._vec(text)

    def _vec(self, t: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]
