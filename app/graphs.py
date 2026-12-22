"""Named top-level graphs, so a paused thread can be resumed later by name."""

from __future__ import annotations

from typing import Any

from app.bootstrap import AppServices

CHAT_GRAPH = "orchestrator"


def build_named_graph(name: str, app: AppServices) -> Any:
    cp = app.persistence.checkpointer
    if name == CHAT_GRAPH:
        from app.orchestrator.graph import build_orchestrator

        return build_orchestrator(
            app.settings, app.gateway, app.registry, guard=app.guard, checkpointer=cp
        )
    spec = app.registry.specs.get(name)
    if spec is None:
        raise KeyError(f"unknown graph {name!r}")
    from app.orchestrator.graph import agent_context

    ctx = agent_context(app.settings, app.gateway, app.registry, name, app.guard)
    return spec.build_graph(ctx, checkpointer=cp)
