"""Event sinks: where events go. The TUI sink lives in app/ui/tui.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from app.observability.redact import mask_data
from app.streaming.events import Event, Thinking, Token


class Sink(Protocol):
    async def handle(self, event: Event) -> None: ...
    async def close(self) -> None: ...


class MultiSink:
    def __init__(self, *sinks: Sink) -> None:
        self.sinks = list(sinks)

    async def handle(self, event: Event) -> None:
        for s in self.sinks:
            await s.handle(event)

    async def close(self) -> None:
        for s in self.sinks:
            await s.close()


class CollectingSink:
    """Keeps events in memory (tests, and scheduled runs that summarize afterwards)."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    async def handle(self, event: Event) -> None:
        self.events.append(event)

    async def close(self) -> None:
        return None


class JsonlSink:
    """One JSON object per line. Token and thinking streams are coalesced per message so the
    log stays readable; thinking is recorded only as a character count."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("a", encoding="utf-8")
        self._tokens: dict[str | None, list[str]] = {}
        self._thinking_chars: dict[str | None, int] = {}
        self._last: Event | None = None

    async def handle(self, event: Event) -> None:
        if isinstance(event, Token):
            self._tokens.setdefault(event.message_id, []).append(event.text)
            self._last = event
            return
        if isinstance(event, Thinking):
            key = event.message_id
            self._thinking_chars[key] = self._thinking_chars.get(key, 0) + len(event.text)
            self._last = event
            return
        self._flush_streams()
        self._write(event.model_dump(mode="json"))

    def _flush_streams(self) -> None:
        if self._last is None:
            return
        base = self._last.model_dump(mode="json", include={"run_id", "agent", "node", "ts"})
        for mid, n in self._thinking_chars.items():
            self._write({**base, "type": "thinking", "message_id": mid, "chars": n})
        for mid, parts in self._tokens.items():
            self._write({**base, "type": "message", "message_id": mid, "text": "".join(parts)})
        self._tokens.clear()
        self._thinking_chars.clear()
        self._last = None

    def _write(self, obj: dict) -> None:
        # logs never hold drafts, email text or tokens (approval payloads carry the draft)
        obj = mask_data(obj, drafts=True)
        self._fh.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    async def close(self) -> None:
        self._flush_streams()
        self._fh.close()

    def __enter__(self) -> JsonlSink:
        return self

    def __exit__(self, *exc: object) -> None:
        if not self._fh.closed:
            self._flush_streams()
            self._fh.close()
