"""Connect configured stdio MCP servers and register their tools as `<server>.<tool>`.

Sessions stay open for the life of the app (one subprocess per server). Each MCP tool becomes
a ToolSpec, so it goes through the same ToolBox policy as local tools: manifest allowlist,
approval tokens for `external` tools, idempotency, redaction, events and tracing.

Side effects come from config (`mcp.<server>.side_effects`), never from the server itself.
A `read_only` server has every tool forced to `read`, and tools with write-like names are
dropped. The coldmail server gets DRY_RUN from `outreach.dry_run`; config cannot override it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from dotenv import dotenv_values

from app.config import ROOT, MCPServerSettings, Settings
from app.registry.tools import REGISTRY, ToolError, ToolSpec, add_tool

log = logging.getLogger(__name__)

WRITE_LIKE = re.compile(
    r"(send|delete|trash|modify|create|update|insert|draft|label|move|archive|batch|remove|"
    r"import|patch|put|write|forward|reply)",
    re.I,
)
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
PASS_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER")


@dataclass
class ServerStatus:
    name: str
    ok: bool
    tools: list[str] = field(default_factory=list)
    error: str | None = None


def expand(value: str, env: dict[str, str | None]) -> str:
    return _VAR.sub(lambda m: env.get(m.group(1)) or "", value)


def server_argv(command: str) -> list[str]:
    argv = shlex.split(command)
    if argv[:3] == ["uv", "run", "python"]:
        argv = ["python", *argv[3:]]
    if argv and argv[0] in ("python", "python3"):
        argv[0] = sys.executable  # this venv's interpreter: no uv startup cost
    return argv


def server_env(name: str, cfg: MCPServerSettings, settings: Settings) -> dict[str, str]:
    source = {**dotenv_values(ROOT / ".env"), **os.environ}
    env = {k: os.environ[k] for k in PASS_ENV if k in os.environ}
    env.update({k: expand(v, source) for k, v in cfg.env.items()})
    env["DRY_RUN"] = "true" if settings.outreach.dry_run else "false"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def parse_result(result: Any) -> Any:
    """CallToolResult -> python value (structured content preferred, then JSON text, then text)."""
    texts = [getattr(c, "text", "") for c in (result.content or []) if hasattr(c, "text")]
    if result.is_error:
        raise ToolError("; ".join(t for t in texts if t)[:500] or "MCP tool failed")
    sc = result.structured_content
    if isinstance(sc, dict):
        return sc["result"] if set(sc) == {"result"} else sc
    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except ValueError:
            return texts[0]
    return "\n".join(texts)


class McpHub:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.stack = AsyncExitStack()
        self.status: dict[str, ServerStatus] = {}
        self.registered: list[str] = []

    async def __aenter__(self) -> McpHub:
        await self.stack.__aenter__()
        for name, cfg in self.settings.mcp.items():
            if cfg is None:
                continue
            try:
                await self._connect(name, cfg)
            except Exception as e:  # one broken server must not stop the app
                msg = f"{e.__class__.__name__}: {e}"[:300]
                log.warning("MCP server %s unavailable: %s", name, msg)
                self.status[name] = ServerStatus(name, False, error=msg)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        for n in self.registered:
            REGISTRY.pop(n, None)
        self.registered.clear()
        try:
            await self.stack.__aexit__(*exc)
        except Exception:
            log.exception("closing MCP sessions failed")

    async def _connect(self, name: str, cfg: MCPServerSettings) -> None:
        from langchain_mcp_adapters.sessions import create_session

        argv = server_argv(cfg.command)
        conn = {
            "transport": "stdio",
            "command": argv[0],
            "args": argv[1:],
            "env": server_env(name, cfg, self.settings),
            "cwd": str(ROOT),
        }
        server_stack = AsyncExitStack()
        try:
            session = await server_stack.enter_async_context(create_session(conn))  # type: ignore[arg-type]
            await session.initialize()
            listed = await session.list_tools()
        except BaseException:
            await server_stack.aclose()
            raise
        self.stack.push_async_callback(server_stack.aclose)
        names = []
        for tool in listed.tools:
            spec = self._spec(name, cfg, session, tool)
            if spec is None:
                continue
            add_tool(spec)
            self.registered.append(spec.name)
            names.append(spec.name)
        self.status[name] = ServerStatus(name, True, names)
        log.info("MCP %s: %d tools", name, len(names))

    def _spec(
        self, server: str, cfg: MCPServerSettings, session: Any, tool: Any
    ) -> ToolSpec | None:
        if cfg.read_only:
            if WRITE_LIKE.search(tool.name):
                log.warning(
                    "dropping write-like tool %s.%s from read-only server", server, tool.name
                )
                return None
            side_effect = "read"
        else:
            side_effect = cfg.side_effects.get(tool.name, cfg.default_side_effect)
        timeout = cfg.timeout_s
        tool_name = tool.name

        async def call(**kwargs: Any) -> Any:
            args = {k: v for k, v in kwargs.items() if v is not None}
            result = await session.call_tool(
                tool_name, arguments=args, read_timeout_seconds=timeout
            )
            return parse_result(result)

        props = (tool.input_schema or {}).get("properties", {})
        return ToolSpec(
            name=f"{server}.{tool.name}",
            description=tool.description or "",
            side_effect=side_effect,  # type: ignore[arg-type]
            func=call,
            redact_args=tuple(cfg.redact.get(tool.name, [])),
            source=f"mcp:{server}",
            params=list(props),
        )
