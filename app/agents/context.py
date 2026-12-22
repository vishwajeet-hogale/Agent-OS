"""What every agent's build_graph(ctx) receives."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.llm.gateway import Gateway


@dataclass
class AgentContext:
    settings: Settings
    gateway: Gateway
