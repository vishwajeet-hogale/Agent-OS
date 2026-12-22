"""Open everything a run needs: gateway, embedder, Postgres, tools, registry, approvals guard."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from app.config import Secrets, Settings
from app.db.session import Persistence, open_persistence
from app.llm.embeddings import Embedder
from app.llm.gateway import Gateway
from app.mcp.hub import McpHub
from app.observability import langfuse as lf
from app.registry.agents import AgentRegistry
from app.registry.tools import REGISTRY, Guard, load_local_tools
from app.tools.deps import ToolDeps, set_tool_deps


@dataclass
class AppServices:
    settings: Settings
    secrets: Secrets
    gateway: Gateway
    embedder: Embedder
    persistence: Persistence
    registry: AgentRegistry
    guard: Guard | None
    traced: bool
    mcp: McpHub | None = None


@asynccontextmanager
async def open_app(
    settings: Settings, secrets: Secrets, *, require_db: bool = False, with_mcp: bool = True
) -> AsyncIterator[AppServices]:
    gateway = Gateway(settings)
    embedder = Embedder(settings)
    load_local_tools()
    traced = lf.init_langfuse(settings, secrets)
    try:
        async with open_persistence(settings, secrets, require_db=require_db) as persist:
            set_tool_deps(ToolDeps(settings, persist.engine, embedder))
            guard: Guard | None = None
            if persist.engine is not None:
                from app.registry.approvals import DbGuard

                guard = DbGuard(persist.engine)
            registry = AgentRegistry.discover(known_tools=set(REGISTRY))
            if not with_mcp:
                yield AppServices(
                    settings, secrets, gateway, embedder, persist, registry, guard, traced
                )
                return
            async with McpHub(settings) as hub:
                yield AppServices(
                    settings, secrets, gateway, embedder, persist, registry, guard, traced, hub
                )
    finally:
        await gateway.aclose()
        await embedder.aclose()
        lf.flush()
