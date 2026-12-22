"""Approvals, one-time approval tokens, and idempotency.

Flow: a graph interrupts with {"kind": "send_email"|"memory_diff", "tool": ..., "tool_args": ...}.
The run loop records it here as a pending approval. When I approve (or edit) it, a random token is
issued; only its hash is stored, bound to the tool name and a hash of the exact final arguments.
The graph resumes with the token, and the ToolBox consumes it (once) before running the tool.
A different recipient, subject or body than the one approved is rejected.
"""

from __future__ import annotations

import hashlib
import json
import secrets as pysecrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.observability import langfuse as lf
from app.registry.tools import ToolRejected

APPROVAL_KINDS = {"send_email", "memory_diff", "db_write"}
Decision = Literal["approved", "edited", "rejected", "revised"]
# revised = I asked the agent to rewrite it (no token; a new approval follows)
SCORES = {"approved": 1.0, "edited": 0.5, "revised": 0.5, "rejected": 0.0}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def args_hash(args: dict[str, Any]) -> str:
    return _sha(json.dumps(args, sort_keys=True, default=str))


class DbGuard:
    """Implements the ToolBox Guard protocol on Postgres."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def consume_token(self, token: str | None, tool: str, args: dict[str, Any]) -> None:
        if not token:
            raise ToolRejected(f"{tool} needs an approval token; nothing was approved")
        async with self.engine.begin() as conn:
            row = (
                await conn.execute(
                    text(
                        "UPDATE approvals SET token_used_at = now() "
                        "WHERE token_hash = :h AND token_used_at IS NULL AND token_tool = :t "
                        "AND token_args_hash = :a AND status IN ('approved', 'edited') "
                        "RETURNING id"
                    ),
                    {"h": _sha(token), "t": tool, "a": args_hash(args)},
                )
            ).first()
        if row is None:
            raise ToolRejected(
                f"approval token for {tool} is invalid, already used, or for different content"
            )

    async def idem_begin(self, key: str) -> bool:
        async with self.engine.begin() as conn:
            row = (
                await conn.execute(
                    text(
                        "INSERT INTO idempotency (key, status) VALUES (:k, 'pending') "
                        "ON CONFLICT (key) DO NOTHING RETURNING key"
                    ),
                    {"k": key},
                )
            ).first()
        return row is not None

    async def idem_finish(self, key: str, ok: bool, result: Any) -> None:
        async with self.engine.begin() as conn:
            if ok:
                await conn.execute(
                    text(
                        "UPDATE idempotency SET status = 'succeeded', "
                        "result_json = CAST(:r AS jsonb) WHERE key = :k"
                    ),
                    {"k": key, "r": json.dumps(result, default=str)},
                )
            else:  # failed: allow a retry (with a fresh approval)
                await conn.execute(
                    text("DELETE FROM idempotency WHERE key = :k AND status = 'pending'"),
                    {"k": key},
                )


@dataclass
class ApprovalRow:
    id: str
    thread_id: str
    run_id: str
    graph: str
    agent: str
    kind: str
    interrupt_id: str | None
    payload: dict[str, Any]
    status: str
    created_at: datetime


class Approvals:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def record(
        self,
        *,
        thread_id: str,
        run_id: str,
        graph: str,
        agent: str,
        kind: str,
        interrupt_id: str | None,
        payload: dict[str, Any],
    ) -> str:
        async with self.engine.begin() as conn:
            if interrupt_id:
                existing = (
                    await conn.execute(
                        text(
                            "SELECT id FROM approvals WHERE thread_id = :t AND interrupt_id = :i "
                            "AND status = 'pending'"
                        ),
                        {"t": thread_id, "i": interrupt_id},
                    )
                ).scalar_one_or_none()
                if existing:
                    return existing
            aid = uuid.uuid4().hex
            await conn.execute(
                text(
                    "INSERT INTO approvals (id, thread_id, run_id, graph, agent, kind, "
                    "interrupt_id, payload_json, status) VALUES (:id, :t, :r, :g, :a, :k, :i, "
                    "CAST(:p AS jsonb), 'pending')"
                ),
                {
                    "id": aid,
                    "t": thread_id,
                    "r": run_id,
                    "g": graph,
                    "a": agent,
                    "k": kind,
                    "i": interrupt_id,
                    "p": json.dumps(payload, default=str),
                },
            )
        return aid

    async def pending(self) -> list[ApprovalRow]:
        async with self.engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT id, thread_id, run_id, graph, agent, kind, interrupt_id, "
                    "payload_json, status, created_at FROM approvals WHERE status = 'pending' "
                    "ORDER BY created_at"
                )
            )
            return [ApprovalRow(*r) for r in rows]

    async def count_pending(self) -> int:
        async with self.engine.connect() as conn:
            return (
                await conn.execute(text("SELECT count(*) FROM approvals WHERE status='pending'"))
            ).scalar_one()

    async def get(self, approval_id: str) -> ApprovalRow | None:
        async with self.engine.connect() as conn:
            r = (
                await conn.execute(
                    text(
                        "SELECT id, thread_id, run_id, graph, agent, kind, interrupt_id, "
                        "payload_json, status, created_at FROM approvals WHERE id = :id"
                    ),
                    {"id": approval_id},
                )
            ).first()
        return ApprovalRow(*r) if r else None

    async def decide(
        self,
        approval_id: str,
        decision: Decision,
        tool_args: dict[str, Any] | None = None,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Record my decision; returns the resume value for the paused graph (with a token)."""
        row = await self.get(approval_id)
        if row is None or row.status != "pending":
            raise ValueError(f"approval {approval_id} is not pending")
        payload = row.payload
        final_args = tool_args if tool_args is not None else payload.get("tool_args")
        token = None
        token_hash = token_tool = token_args = None
        if decision in ("approved", "edited") and payload.get("tool"):
            token = pysecrets.token_urlsafe(32)
            token_hash, token_tool = _sha(token), payload["tool"]
            token_args = args_hash(final_args or {})
        async with self.engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE approvals SET status = :s, decision_json = CAST(:d AS jsonb), "
                    "token_hash = :th, token_tool = :tt, token_args_hash = :ta, decided_at = :now "
                    "WHERE id = :id AND status = 'pending'"
                ),
                {
                    "s": decision,
                    "d": json.dumps(
                        {
                            "decision": decision,
                            **({"instruction": instruction} if instruction else {}),
                        }
                    ),
                    "th": token_hash,
                    "tt": token_tool,
                    "ta": token_args,
                    "now": datetime.now(UTC),
                    "id": approval_id,
                },
            )
            trace_id = (
                await conn.execute(
                    text("SELECT langfuse_trace_id FROM runs WHERE run_id = :r"), {"r": row.run_id}
                )
            ).scalar_one_or_none()
        if trace_id:
            lf.score(trace_id, "approval", SCORES[decision], comment=f"{row.kind}: {decision}")
        return {
            "decision": decision,
            "token": token,
            "tool_args": final_args,
            "approval_id": approval_id,
            "instruction": instruction,
        }
