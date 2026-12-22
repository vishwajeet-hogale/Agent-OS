"""What every agent's build_graph(ctx) receives."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import Settings
from app.llm.gateway import Gateway
from app.registry.tools import ToolBox


@dataclass
class AgentContext:
    settings: Settings
    gateway: Gateway
    tools: ToolBox | None = None
    name: str = ""
    thinking_overrides: dict[str, bool] = field(default_factory=dict)
    capabilities: str = ""  # generated summary of agents and tools (for the chat prompt)

    def thinking(self, node: str) -> bool:
        """Per-agent override (manifest) beats config, but the master switch always wins."""
        if not self.settings.thinking.enabled:
            return False
        if node in self.thinking_overrides:
            return self.thinking_overrides[node]
        return self.settings.thinking.for_node(node)
