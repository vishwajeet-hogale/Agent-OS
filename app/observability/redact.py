"""Keep drafts, email text and secrets out of traces and logs.

Safety rule: no secrets or full email bodies in logs; traces may contain drafts only when
`langfuse.trace_drafts` is true. Three layers enforce it:

- `mask_data` is installed as the Langfuse client's mask, so every traced input/output has
  sensitive keys replaced (drafts only when trace_drafts is off; secrets and received email text always).
- `Sealed` is a dict whose repr hides sensitive values. Interrupt payloads use it because
  LangGraph interrupts surface as exceptions whose str() lands in trace status messages.
- `without_tracing(config)` removes Langfuse handlers for an LLM call that writes draft text.
"""

from __future__ import annotations

from typing import Any

DRAFT_KEYS = frozenset({"body", "draft", "personal_line", "html"})
ALWAYS_KEYS = frozenset(
    {
        "token",
        "approval_token",
        "access_token",
        "refresh_token",
        "client_secret",
        "password",
        "secret",
        "email_text",
        "message_text",
        "messages_text",
    }
)


def _hidden(v: Any) -> str:
    return f"<redacted {len(str(v))} chars>"


def mask_data(data: Any, *, drafts: bool = True, _depth: int = 0) -> Any:
    """Return a copy of `data` with sensitive keys replaced. `drafts=True` also hides drafts."""
    if _depth > 12:
        return data
    keys = ALWAYS_KEYS | DRAFT_KEYS if drafts else ALWAYS_KEYS
    if isinstance(data, dict):
        return {
            k: (
                _hidden(v)
                if isinstance(k, str) and k in keys and v is not None
                else mask_data(v, drafts=drafts, _depth=_depth + 1)
            )
            for k, v in data.items()
        }
    if isinstance(data, list | tuple):
        return type(data)(mask_data(v, drafts=drafts, _depth=_depth + 1) for v in data)
    dump = getattr(data, "model_dump", None)
    if callable(dump) and not isinstance(data, type):
        try:
            return mask_data(dump(), drafts=drafts, _depth=_depth + 1)
        except Exception:
            return data
    return data


def langfuse_mask(trace_drafts: bool):
    def mask(*, data: Any, **_: Any) -> Any:
        try:
            return mask_data(data, drafts=not trace_drafts)
        except Exception:
            return "<unmaskable>"

    return mask


class Sealed(dict):
    """A dict whose repr/str never shows draft text or secrets (serializes as a plain dict)."""

    def __repr__(self) -> str:
        return f"Sealed({mask_data(dict(self), drafts=True)!r})"

    __str__ = __repr__


def without_tracing(config: Any) -> Any:
    """A copy of a RunnableConfig with Langfuse callback handlers removed."""
    if not config or not config.get("callbacks"):
        return config
    try:
        from langfuse.langchain import CallbackHandler
    except Exception:  # langfuse not importable: nothing to strip
        return config
    cbs = config["callbacks"]
    if isinstance(cbs, list):
        new: Any = [c for c in cbs if not isinstance(c, CallbackHandler)]
    else:  # a callback manager (inside a graph node)
        new = cbs.copy()
        for h in list(new.handlers) + list(new.inheritable_handlers):
            if isinstance(h, CallbackHandler):
                new.remove_handler(h)
    return {**config, "callbacks": new}
