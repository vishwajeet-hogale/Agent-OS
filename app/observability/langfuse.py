"""Langfuse wiring: one client per process, a callback handler on every graph run.

Keys come from .env (pydantic Secrets), not os.environ, so the client is built explicitly.
If tracing is disabled or keys are missing, everything here is a no-op.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import Secrets, Settings
from app.observability.redact import langfuse_mask

log = logging.getLogger(__name__)

_client: Any = None
_public_key: str | None = None


def init_langfuse(settings: Settings, secrets: Secrets) -> bool:
    global _client, _public_key
    if _client is not None:
        return True
    if not settings.langfuse.enabled or not secrets.langfuse_configured:
        return False
    from langfuse import Langfuse

    assert secrets.langfuse_public_key and secrets.langfuse_secret_key
    _public_key = secrets.langfuse_public_key.get_secret_value()
    _client = Langfuse(
        public_key=_public_key,
        secret_key=secrets.langfuse_secret_key.get_secret_value(),
        base_url=secrets.langfuse_base_url,
        environment=secrets.langfuse_tracing_environment,
        mask=langfuse_mask(settings.langfuse.trace_drafts),
    )
    return True


def enabled() -> bool:
    return _client is not None


def run_callbacks() -> list[Any]:
    """A fresh handler per run, so `last_trace_id` belongs to this run."""
    if _client is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler(public_key=_public_key)]


def trace_metadata(
    settings: Settings, *, thread_id: str, intent: str, agents: list[str]
) -> dict[str, Any]:
    return {
        "langfuse_session_id": thread_id,
        "langfuse_user_id": settings.langfuse.user_id,
        "langfuse_tags": agents,
        "langfuse_trace_name": intent,
    }


def trace_id_of(callbacks: list[Any]) -> str | None:
    for cb in callbacks:
        if tid := getattr(cb, "last_trace_id", None):
            return tid
    return None


def score(trace_id: str, name: str, value: float, comment: str | None = None) -> None:
    if _client is None:
        return
    try:
        _client.create_score(trace_id=trace_id, name=name, value=value, comment=comment)
    except Exception:
        log.exception("langfuse score failed")


def flush() -> None:
    if _client is not None:
        try:
            _client.flush()
        except Exception:
            log.exception("langfuse flush failed")


def auth_check() -> bool:
    return bool(_client is not None and _client.auth_check())
