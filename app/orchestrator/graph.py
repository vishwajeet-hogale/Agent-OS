"""Orchestrator graph. Each chat agent is a node that runs the agent's subgraph, so streamed events
carry the agent's name in their namespace and independent steps run in parallel via Send."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agents.context import AgentContext
from app.config import Settings
from app.llm.gateway import Gateway
from app.orchestrator.nodes import Nodes
from app.orchestrator.state import OrchestratorState
from app.registry.agents import AgentRegistry
from app.registry.tools import Guard, ToolBox

NAME = "orchestrator"


def agent_context(
    settings: Settings, gateway: Gateway, registry: AgentRegistry, name: str, guard: Guard | None
) -> AgentContext:
    spec = registry.get(name)
    allowlist = list(settings.paths.allowlist)
    tools = ToolBox(name, spec.manifest.tools, allowlist=allowlist, guard=guard)
    from app.registry.capabilities import capabilities_text

    return AgentContext(
        settings,
        gateway,
        tools,
        name,
        dict(spec.manifest.thinking_node_overrides),
        capabilities=capabilities_text(registry),
    )


def build_orchestrator(
    settings: Settings,
    gateway: Gateway,
    registry: AgentRegistry,
    *,
    guard: Guard | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    n = Nodes(settings, gateway, registry)
    g = StateGraph(OrchestratorState)
    g.add_node("start", n.start)
    g.add_node("classify_intent", n.classify_intent)
    g.add_node("confirm_intent", n.confirm_intent)
    g.add_node("check_requirements", n.check_requirements)
    g.add_node("ask_user", n.ask_user)
    g.add_node("give_up", n.give_up)
    g.add_node("plan", n.plan)
    g.add_node("gate", n.gate)
    g.add_node("aggregate", n.aggregate)
    agent_names = []
    for spec in registry.chat_agents():
        ctx = agent_context(settings, gateway, registry, spec.name, guard)
        g.add_node(spec.name, n.agent_node(spec, spec.build_graph(ctx)))
        g.add_edge(spec.name, "gate")
        agent_names.append(spec.name)

    g.add_edge(START, "start")
    g.add_edge("start", "classify_intent")
    g.add_conditional_edges(
        "classify_intent",
        lambda s: "confirm_intent" if s.get("confirm") else "check_requirements",
        ["confirm_intent", "check_requirements"],
    )
    g.add_edge("confirm_intent", "check_requirements")

    def after_check(s: OrchestratorState) -> str:
        if not s.get("missing"):
            return "plan"
        if s.get("ask_rounds", 0) >= settings.orchestrator.max_ask_rounds:
            return "give_up"
        return "ask_user"

    g.add_conditional_edges("check_requirements", after_check, ["plan", "ask_user", "give_up"])
    g.add_edge("ask_user", "check_requirements")
    g.add_edge("give_up", END)
    g.add_conditional_edges("plan", n.route_ready, [*agent_names, "aggregate"])
    g.add_conditional_edges("gate", n.route_ready, [*agent_names, "aggregate"])
    g.add_edge("aggregate", END)
    return g.compile(checkpointer=checkpointer, name=NAME)
