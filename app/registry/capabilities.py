"""A capabilities summary generated from the agent manifests and the tool registry, so the chat
system prompt always matches what is actually installed (no hand-kept list to go stale)."""

from __future__ import annotations

from app.registry.agents import AgentRegistry
from app.registry.tools import REGISTRY

TRIGGER = {"chat": "on request", "schedule": "scheduled", "both": "on request + scheduled"}


def capabilities_text(registry: AgentRegistry) -> str:
    lines = ["## Specialist agents (I route your request to them automatically)"]
    for name, spec in sorted(registry.specs.items()):
        m = spec.manifest
        ex = f' e.g. "{m.examples[0]}"' if m.examples else ""
        lines.append(f"- **{name}** ({TRIGGER[m.trigger]}): {m.description}.{ex}")
    lines += ["", "## Tools the agents use (each agent may only use the ones in its manifest)"]
    groups: dict[str, list[str]] = {}
    for name, t in sorted(REGISTRY.items()):
        tag = t.side_effect
        if t.needs_token:
            tag += ", needs your approval"
        groups.setdefault(name.split(".")[0], []).append(f"{name} [{tag}]")
    for group, tools in groups.items():
        lines.append(f"- {group}: " + "; ".join(tools))
    return "\n".join(lines)
