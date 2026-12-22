"""Shared services that tool implementations need, set once at startup (or by tests)."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import Settings
from app.llm.embeddings import Embedder


@dataclass
class ToolDeps:
    settings: Settings
    engine: AsyncEngine | None
    embedder: Embedder | None


_deps: ToolDeps | None = None


def set_tool_deps(deps: ToolDeps) -> None:
    global _deps
    _deps = deps


def deps() -> ToolDeps:
    if _deps is None:
        raise RuntimeError("tool dependencies not initialised (call set_tool_deps at startup)")
    return _deps


def engine() -> AsyncEngine:
    e = deps().engine
    if e is None:
        raise RuntimeError("this tool needs Postgres, which is not reachable")
    return e
