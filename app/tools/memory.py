"""memory.md: recent activity for the curator, and the approval-gated write."""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import text

from app.registry.tools import register_tool
from app.tools.deps import engine


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def read_memory(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


@register_tool(
    "memory.activity",
    "My runs since a time (default: since the last memory curator run, at most 3 days)",
    "read",
)
async def activity(since: str | None = None, limit: int = 200) -> dict[str, Any]:
    async with engine().connect() as conn:
        if since:
            start = datetime.fromisoformat(since)
        else:
            last = (
                await conn.execute(
                    text(
                        "SELECT max(started_at) FROM runs WHERE intent = 'memory_curator' "
                        "AND status IN ('ok', 'interrupted')"
                    )
                )
            ).scalar_one_or_none()
            floor = datetime.now(UTC) - timedelta(days=3)
            start = max(last, floor) if last else datetime.now(UTC) - timedelta(days=1)
        rows = (
            await conn.execute(
                text(
                    "SELECT started_at, trigger, intent, status, request, summary FROM runs "
                    "WHERE started_at > :s AND coalesce(intent, '') <> 'memory_curator' "
                    "ORDER BY started_at LIMIT :n"
                ),
                {"s": start, "n": limit},
            )
        ).all()
    return {
        "since": start.isoformat(),
        "runs": [
            {
                "at": r[0].isoformat(),
                "trigger": r[1],
                "intent": r[2],
                "status": r[3],
                "request": (r[4] or "")[:600],
                "summary": (r[5] or "")[:400],
            }
            for r in rows
        ],
    }


@register_tool(
    "memory.write",
    "Replace memory.md with approved content (refuses if the file changed since the proposal)",
    "write",
    requires_approval=True,
    path_args=("path",),
)
async def write_memory(path: str, content: str, base_hash: str) -> dict[str, Any]:
    p = Path(path).expanduser()
    current = read_memory(p)
    if content_hash(current) != base_hash:
        raise ValueError("memory.md changed since this proposal; run the curator again")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".memory-", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(content if content.endswith("\n") else content + "\n")
    os.replace(tmp, p)
    return {"path": str(p), "bytes": p.stat().st_size}
