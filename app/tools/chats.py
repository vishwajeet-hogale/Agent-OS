"""Tools over long-term chat memory, for any agent that lists them in its manifest."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.memory.chat_store import store_from_deps, time_window
from app.registry.tools import register_tool


@register_tool(
    "chats.search",
    "Search my past chat sessions (turns and session summaries) by meaning and keywords",
    "read",
)
async def search_chats(
    query: str,
    k: int = 5,
    kind: str | None = None,
    since: str | None = None,
    until: str | None = None,
    exclude_thread: str | None = None,
    exclude_recent: int = 6,
    exclude_intents: list[str] | None = None,
) -> list[dict[str, Any]]:
    """`kind` is turn or session. Dates are ISO; if absent, phrases like 'last week' in the
    query set the window. `exclude_thread` skips that thread's last `exclude_recent` turns."""
    store = store_from_deps()
    start = datetime.fromisoformat(since) if since else None
    end = datetime.fromisoformat(until) if until else None
    if start is None and end is None:
        start, end = time_window(query)
    hits = await store.search(
        query,
        k=max(1, min(k, 20)),
        kinds=[kind] if kind else None,
        since=start,
        until=end,
        exclude_recent=(exclude_thread, exclude_recent) if exclude_thread else None,
        exclude_intents=exclude_intents,
    )
    return [h.as_dict() for h in hits]


@register_tool("chats.session", "The turns of one past chat session, oldest first", "read")
async def session(thread_id: str, limit: int = 30) -> list[dict[str, Any]]:
    turns = await store_from_deps().session_turns(thread_id, limit=max(1, min(limit, 100)))
    return [{**t, "at": t["at"].isoformat()} for t in turns]
