"""Tool registry and the enforcement layer every tool call goes through.

Each tool declares a side effect:
  read      no effect outside agent-os
  write     changes agent-os data or files (files only inside paths.allowlist)
  external  affects the outside world (sending email): needs a valid one-time approval token
Tools with `requires_approval=True` (e.g. writing memory.md) also need a token.
Calls whose idempotency key already succeeded are rejected.

Agents never call tools directly: they get a `ToolBox` limited to their manifest's tool list.
Every call emits ToolCall / ToolResult events and is traced as a LangChain run.
"""

from __future__ import annotations

import inspect
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableConfig, RunnableLambda

from app.llm.gateway import emit_custom

log = logging.getLogger(__name__)

SideEffect = Literal["read", "write", "external"]


@dataclass
class ToolSpec:
    name: str
    description: str
    side_effect: SideEffect
    func: Callable[..., Awaitable[Any]]
    requires_approval: bool = False
    idempotency_key: Callable[[dict[str, Any]], str] | None = None
    path_args: tuple[str, ...] = ()  # args holding filesystem paths this tool writes to
    redact_args: tuple[str, ...] = ()  # args never shown in events, logs or traces
    source: str = "local"  # local | mcp:<server>
    params: list[str] = field(default_factory=list)

    @property
    def needs_token(self) -> bool:
        return self.side_effect == "external" or self.requires_approval


REGISTRY: dict[str, ToolSpec] = {}


def register_tool(
    name: str,
    description: str,
    side_effect: SideEffect,
    *,
    requires_approval: bool = False,
    idempotency_key: Callable[[dict[str, Any]], str] | None = None,
    path_args: tuple[str, ...] = (),
    redact_args: tuple[str, ...] = (),
):
    def deco(fn: Callable[..., Awaitable[Any]]):
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"tool {name} must be async")
        add_tool(
            ToolSpec(
                name=name,
                description=description,
                side_effect=side_effect,
                func=fn,
                requires_approval=requires_approval,
                idempotency_key=idempotency_key,
                path_args=path_args,
                redact_args=redact_args,
                params=list(inspect.signature(fn).parameters),
            )
        )
        return fn

    return deco


def add_tool(spec: ToolSpec) -> None:
    if spec.name in REGISTRY and REGISTRY[spec.name].func is not spec.func:
        log.info("tool %s re-registered", spec.name)
    REGISTRY[spec.name] = spec


def load_local_tools() -> None:
    """Import the modules that register local tools."""
    import app.tools.chats
    import app.tools.db_admin
    import app.tools.db_tools
    import app.tools.fs
    import app.tools.interviews
    import app.tools.memory
    import app.tools.pdf
    import app.tools.vectors  # noqa: F401


class ToolError(Exception):
    pass


class ToolRejected(ToolError):
    """Blocked by policy (not allowed, no approval, duplicate, outside allowlist)."""


class Guard(Protocol):
    """Approval tokens and idempotency (implemented in app/registry/approvals.py)."""

    async def consume_token(self, token: str | None, tool: str, args: dict[str, Any]) -> None: ...
    async def idem_begin(self, key: str) -> bool: ...
    async def idem_finish(self, key: str, ok: bool, result: Any) -> None: ...


class ToolBox:
    """The tools one agent may use, with policy enforcement and events."""

    def __init__(
        self,
        agent: str,
        allowed: list[str],
        *,
        allowlist: list[Path],
        guard: Guard | None = None,
    ) -> None:
        self.agent = agent
        self.allowed = list(allowed)
        self.allowlist = [p.resolve() for p in allowlist]
        self.guard = guard

    def specs(self) -> list[ToolSpec]:
        return [REGISTRY[n] for n in self.allowed if n in REGISTRY]

    async def call(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        approval_token: str | None = None,
        idempotency_key: str | None = None,
        config: RunnableConfig | None = None,
    ) -> Any:
        """Run a tool under policy. `idempotency_key` overrides the tool's own key function."""
        args = dict(args or {})
        call_id = uuid.uuid4().hex[:12]
        if name not in self.allowed:
            raise ToolRejected(f"agent {self.agent!r} is not allowed to use tool {name!r}")
        spec = REGISTRY.get(name)
        if spec is None:
            raise ToolError(f"tool {name!r} is not registered (is its MCP server configured?)")
        shown = _redact(args, spec.redact_args)
        emit_custom({"type": "tool_call", "tool_call_id": call_id, "name": name, "args": shown})
        key: str | None = None
        began = False
        try:
            self._check_paths(spec, args)
            if spec.needs_token:
                if self.guard is None:
                    raise ToolRejected(f"{name} needs an approval token but no guard is set")
                await self.guard.consume_token(approval_token, name, args)
            if idempotency_key is not None or spec.idempotency_key is not None:
                key = idempotency_key or spec.idempotency_key(args)  # type: ignore[misc]
                if self.guard is not None:
                    if not await self.guard.idem_begin(key):
                        raise ToolRejected(f"{name} already done for {key!r}; not repeating it")
                    began = True

            async def run(_: Any) -> Any:
                return await spec.func(**args)

            # traced as its own run; the trace sees redacted args only
            result = await RunnableLambda(run, name=f"tool:{name}").ainvoke(shown, config)
        except Exception as e:
            if began and key and self.guard is not None:
                await self.guard.idem_finish(key, False, None)
            emit_custom(
                {
                    "type": "tool_result",
                    "tool_call_id": call_id,
                    "name": name,
                    "output": f"{e.__class__.__name__}: {e}"[:500],
                    "is_error": True,
                }
            )
            raise
        if began and key and self.guard is not None:
            await self.guard.idem_finish(key, True, result)
        emit_custom(
            {
                "type": "tool_result",
                "tool_call_id": call_id,
                "name": name,
                "output": _summarize(result, spec.redact_args),
                "is_error": False,
            }
        )
        return result

    def _check_paths(self, spec: ToolSpec, args: dict[str, Any]) -> None:
        if spec.side_effect == "read":
            return
        for arg in spec.path_args:
            if arg in args and args[arg] is not None:
                ensure_in_allowlist(Path(str(args[arg])), self.allowlist)


def ensure_in_allowlist(path: Path, allowlist: list[Path]) -> Path:
    """Resolve symlinks and `..`; the target must be an allowlisted file or inside one's folder."""
    target = path.expanduser().resolve()
    for allowed in allowlist:
        allowed = allowed.resolve()
        if target == allowed or allowed in target.parents:
            return target
    raise ToolRejected(f"writing to {target} is outside paths.allowlist")


def _redact(args: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    out = {}
    for k, v in args.items():
        if k in keys and v is not None:
            out[k] = f"<redacted {len(str(v))} chars>"
        else:
            out[k] = v
    return out


def _summarize(result: Any, redact: tuple[str, ...]) -> str:
    if isinstance(result, dict):
        result = _redact(result, redact)
    try:
        text = result if isinstance(result, str) else json.dumps(result, default=str)
    except (TypeError, ValueError):
        text = repr(result)
    return text if len(text) <= 500 else text[:499] + "…"
