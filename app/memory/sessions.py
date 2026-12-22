"""Nightly: summarize idle chat sessions into one searchable `session` row each."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm.gateway import STRUCTURED_TAG, Gateway
from app.memory.chat_store import ChatStore
from app.prompts import load_prompt

log = logging.getLogger(__name__)

NODE = "chat_memory"
MAX_TRANSCRIPT = 12000


def transcript(turns: list[dict[str, Any]]) -> str:
    parts = [
        f"[{t['at']:%Y-%m-%d %H:%M}] Me: {t['user']}\nAssistant: {(t['assistant'] or '')[:800]}"
        for t in turns
    ]
    out = "\n\n".join(parts)
    return out[-MAX_TRANSCRIPT:]  # keep the end if a session is very long


async def summarize_sessions(
    store: ChatStore, gateway: Gateway, *, config: Any = None, limit: int = 20
) -> dict[str, Any]:
    """Summarize sessions that are idle and new or changed. Failures skip that session only."""
    done, failed = [], []
    system = load_prompt(__file__, "session_summary.md")
    for thread_id, n_turns in await store.sessions_to_summarize(limit=limit):
        turns = await store.session_turns(thread_id, limit=60)
        if not turns:
            continue
        msgs = [SystemMessage(content=system), HumanMessage(content=transcript(turns))]
        try:
            res = await gateway.ainvoke(
                msgs, node=NODE, config=config, thinking=False, tags=(STRUCTURED_TAG,)
            )
            summary = str(res.content).strip()
            if not summary:
                raise ValueError("empty summary")
            await store.upsert_session(thread_id, summary[:2000], n_turns)
            done.append(thread_id)
        except Exception as e:
            log.warning("session summary failed for %s: %s", thread_id, e)
            failed.append(thread_id)
    embedded = await store.embed_missing()
    return {"summarized": done, "failed": failed, "embedded": embedded}
