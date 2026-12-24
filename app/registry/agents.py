"""Agent registry: every folder in app/agents with a manifest.yaml is an agent.

Adding an agent = adding a folder with `manifest.yaml`, `schemas.py` (input/output models) and
`graph.py` exposing `build_graph(ctx)` and `summarize(result) -> str`.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

AGENTS_DIR = Path(__file__).resolve().parent.parent / "agents"


class Manifest(BaseModel):
    name: str
    description: str
    intents: list[str]
    input_schema: str
    output_schema: str
    tools: list[str] = Field(default_factory=list)
    thinking_node_overrides: dict[str, bool] = Field(default_factory=dict)
    # upstream agent -> {my_input_field: upstream_output_field}
    depends_on: dict[str, dict[str, str]] = Field(default_factory=dict)
    trigger: Literal["chat", "schedule", "both"] = "chat"
    examples: list[str] = Field(default_factory=list)  # sample prompts for intent routing
    keywords: list[str] = Field(default_factory=list)  # strong routing hints
    patterns: list[str] = Field(default_factory=list)  # regex routing hints (case ignored)
    streams_answer: bool = False  # its LLM tokens are the user-facing answer

    @field_validator("patterns")
    @classmethod
    def _compiles(cls, v: list[str]) -> list[str]:
        for p in v:
            re.compile(p)  # a bad pattern fails discovery, not a chat turn
        return v


@dataclass
class AgentSpec:
    manifest: Manifest
    graph_module: ModuleType
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def build_graph(self) -> Callable[..., Any]:
        return self.graph_module.build_graph

    def summarize(self, result: dict[str, Any]) -> str:
        fn = getattr(self.graph_module, "summarize", None)
        model = self.output_model.model_validate(result)
        return fn(model) if fn else model.model_dump_json(indent=2)


class ManifestError(Exception):
    pass


class AgentRegistry:
    def __init__(self, specs: dict[str, AgentSpec]) -> None:
        self.specs = specs

    @classmethod
    def discover(cls, root: Path = AGENTS_DIR, known_tools: set[str] | None = None):
        specs: dict[str, AgentSpec] = {}
        intents: dict[str, str] = {}
        for mf in sorted(root.glob("*/manifest.yaml")):
            folder = mf.parent
            try:
                manifest = Manifest.model_validate(yaml.safe_load(mf.read_text()))
            except Exception as e:
                raise ManifestError(f"{mf}: {e}") from e
            if manifest.name != folder.name:
                raise ManifestError(f"{mf}: name {manifest.name!r} must match folder name")
            pkg = f"app.agents.{folder.name}"
            schemas = importlib.import_module(f"{pkg}.schemas")
            graph_module = importlib.import_module(f"{pkg}.graph")
            try:
                inp = getattr(schemas, manifest.input_schema)
                out = getattr(schemas, manifest.output_schema)
            except AttributeError as e:
                raise ManifestError(f"{mf}: {e}") from e
            if not hasattr(graph_module, "build_graph"):
                raise ManifestError(f"{pkg}.graph has no build_graph(ctx)")
            if known_tools is not None:
                missing = [
                    t
                    for t in manifest.tools
                    if t not in known_tools and "." in t and not _is_mcp_tool(t)
                ]
                if missing:
                    raise ManifestError(f"{mf}: unknown tools {missing}")
            for intent in manifest.intents:
                if intent in intents:
                    raise ManifestError(
                        f"intent {intent!r} claimed by {intents[intent]} and {manifest.name}"
                    )
                intents[intent] = manifest.name
            specs[manifest.name] = AgentSpec(manifest, graph_module, inp, out)
        return cls(specs)

    def get(self, name: str) -> AgentSpec:
        return self.specs[name]

    def by_intent(self, intent: str) -> AgentSpec | None:
        for spec in self.specs.values():
            if intent in spec.manifest.intents:
                return spec
        return None

    def chat_agents(self) -> list[AgentSpec]:
        return [s for s in self.specs.values() if s.manifest.trigger in ("chat", "both")]

    def intent_catalog(self) -> list[dict[str, Any]]:
        out = []
        for s in self.chat_agents():
            for intent in s.manifest.intents:
                out.append(
                    {
                        "intent": intent,
                        "agent": s.name,
                        "description": s.manifest.description,
                        "examples": s.manifest.examples,
                    }
                )
        return out


MCP_PREFIXES = ("coldmail.", "gmail.")


def _is_mcp_tool(name: str) -> bool:
    return name.startswith(MCP_PREFIXES)
