"""Long-term chat memory in Postgres: every chat turn, plus a summary per session.

Search is hybrid:
* vector: nomic embeddings in `chat_memory.embedding`, searched through an ivfflat (IVF) index
  that is (re)built with lists = max(1, rows // 1000) whenever that number changes; probes are
  capped at lists, so recall stays exact while the table is small, and pgvector's iterative
  scan keeps filtered queries (by kind, thread, date) from returning too few rows;
* keyword: a generated `tsvector` with a GIN index, queried with OR-ed terms, so names and
  rare words (a company, a person) are found even when the embedding misses them.
The two lists are fused with reciprocal rank fusion.

Nothing secret-looking is stored (`scrub_secrets`), turns are truncated, and a failed embedding
never loses the turn: it is stored without one and embedded later (`embed_missing`).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import Settings
from app.observability.redact import scrub_secrets

log = logging.getLogger(__name__)

INDEX_NAME = "ix_chat_memory_embedding_ivf"
RRF_K = 60
_STOP_TEXT = """a about above after again all also am an and any are as ask asked at be been before being
    below between both but by can could did do does doing done down during each else ever few for
    from further get got had has have having he her here hers him his how i if in into is it its
    just know last let like me mean month more most my myself no nor not now of off on once only or
    other our ours out over own past please recall remember remind said same say see she should so
    some such talk talked tell than that the their them then there these they thing things think
    this those through to today told too under until up very want was we week were what when where
    which while who whom why will with would yesterday you your yours discuss discussed earlier
    previous previously chat chats conversation conversations again"""
STOPWORDS = frozenset(_STOP_TEXT.split())


@dataclass
class Hit:
    id: int
    kind: str  # turn | session
    thread_id: str
    content: str
    at: datetime
    similarity: float | None  # cosine similarity, None if not a vector hit
    keyword: bool  # matched enough query terms
    score: float  # fused rank score

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["at"] = self.at.isoformat()
        if self.similarity is not None:
            d["similarity"] = round(self.similarity, 3)
        d["score"] = round(self.score, 4)
        return d


def hit_from_dict(d: dict[str, Any]) -> Hit:
    """Inverse of Hit.as_dict (tool results come back as dicts)."""
    return Hit(
        id=d["id"],
        kind=d["kind"],
        thread_id=d["thread_id"],
        content=d["content"],
        at=datetime.fromisoformat(d["at"]),
        similarity=d.get("similarity"),
        keyword=d.get("keyword", False),
        score=d.get("score", 0.0),
    )


# ----- pure helpers ---------------------------------------------------------------------------


def turn_content(user: str, assistant: str, max_chars: int) -> str:
    """The searchable text of one turn; the user's words keep at least half the budget."""
    user, assistant = user.strip(), assistant.strip()
    u = user[: max(max_chars // 2, max_chars - len(assistant))]
    a = assistant[: max(0, max_chars - len(u))]
    return f"User: {u}\nAssistant: {a}".strip()


def query_terms(query: str, limit: int = 12) -> list[str]:
    """Content words of a query (lowercase, deduplicated, stopwords dropped)."""
    out: list[str] = []
    for w in re.findall(r"[a-z0-9][a-z0-9+#.-]*[a-z0-9+#]|[a-z0-9]", query.lower()):
        w = w.strip(".-")
        if (len(w) < 3 and not w.isdigit()) or w in STOPWORDS or w in out:
            continue
        out.append(w)
    return out[:limit]


def keyword_query(terms: list[str]) -> str | None:
    """An OR tsquery source for to_tsquery; only [a-z0-9] pieces reach Postgres."""
    parts = []
    for t in terms:
        for piece in re.findall(r"[a-z0-9]+", t):
            if len(piece) >= 2 and piece not in STOPWORDS and piece not in parts:
                parts.append(piece)
    return " | ".join(parts) or None


def terms_matched(terms: list[str], content: str) -> int:
    low = content.lower()
    return sum(1 for t in terms if t[: max(4, len(t) - 2)] in low)


def time_window(query: str, now: datetime | None = None) -> tuple[datetime | None, datetime | None]:
    """(since, until) from phrases like 'yesterday', 'last week', 'past 3 days', 'this month'."""
    now = now or datetime.now(UTC)
    q = query.lower()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if "yesterday" in q:
        return day - timedelta(days=1), day
    if re.search(r"\btoday\b|\bthis morning\b|\bearlier today\b", q):
        return day, None
    if m := re.search(r"\b(?:last|past)\s+(\d{1,3})\s+(day|week|month)s?\b", q):
        n, unit = int(m.group(1)), m.group(2)
        days = n * {"day": 1, "week": 7, "month": 30}[unit]
        return now - timedelta(days=days), None
    if re.search(r"\b(?:last|past|this)\s+week\b", q):
        return now - timedelta(days=7), None
    if re.search(r"\b(?:last|past|this)\s+month\b", q):
        return now - timedelta(days=31), None
    if re.search(r"\bfew days ago\b|\bthe other day\b", q):
        return now - timedelta(days=5), None
    return None, None


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def format_hits(hits: list[Hit], budget: int) -> str:
    """Dated bullet lines for a prompt, within a character budget."""
    lines, used = [], 0
    for h in hits:
        label = "session summary" if h.kind == "session" else "past chat"
        body = h.content.replace("\n", " / ")
        room = budget - used - 40
        if room < 120:
            break
        body = body[:room] + ("…" if len(body) > room else "")
        line = f"- [{h.at:%Y-%m-%d}, {label}] {body}"
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


# ----- the store ------------------------------------------------------------------------------


class ChatStore:
    def __init__(self, engine: AsyncEngine, embedder: Any | None, settings: Settings) -> None:
        self.engine = engine
        self.embedder = embedder
        self.settings = settings
        self.cfg = settings.chat_memory
        self._dim_checked = False

    # --- writing ---

    async def record_turn(
        self,
        *,
        thread_id: str,
        run_id: str,
        user: str,
        assistant: str,
        intents: list[str] | None = None,
        at: datetime | None = None,
        embed: bool = True,
    ) -> int | None:
        """Store one chat turn; returns its id, or None if not stored (disabled/excluded/empty)."""
        if not self.cfg.enabled or not (user or "").strip() or not (assistant or "").strip():
            return None
        intents = intents or []
        if set(intents) & set(self.cfg.exclude_intents):
            return None
        max_chars = self.cfg.max_turn_chars
        user_s = scrub_secrets(user)[:max_chars]
        asst_s = scrub_secrets(assistant)[:max_chars]
        content = turn_content(user_s, asst_s, max_chars)
        vec = await self._embed_doc(content) if embed else None
        async with self.engine.begin() as conn:
            if vec is not None:
                await self._check_dim(conn)
            row_id = (
                await conn.execute(
                    text(
                        "INSERT INTO chat_memory (kind, thread_id, run_id, intents, user_text, "
                        "assistant_text, content, embedding, created_at, updated_at) VALUES "
                        "('turn', :t, :r, CAST(:i AS jsonb), :u, :a, :c, CAST(:e AS vector), "
                        "coalesce(:at, now()), now()) "
                        "ON CONFLICT (run_id) DO NOTHING RETURNING id"
                    ),
                    {
                        "t": thread_id,
                        "r": run_id,
                        "i": _json(intents),
                        "u": user_s,
                        "a": asst_s,
                        "c": content,
                        "e": _vec(vec) if vec is not None else None,
                        "at": at,
                    },
                )
            ).scalar_one_or_none()
            if vec is not None:
                await self.ensure_index(conn)
        return row_id

    async def upsert_session(self, thread_id: str, summary: str, turns: int) -> None:
        """Insert or replace the session summary row of a thread."""
        summary = scrub_secrets(summary).strip()
        if not summary:
            return
        vec = await self._embed_doc(summary)
        async with self.engine.begin() as conn:
            if vec is not None:
                await self._check_dim(conn)
            await conn.execute(
                text(
                    "INSERT INTO chat_memory (kind, thread_id, content, turns, embedding, "
                    "created_at, updated_at) VALUES ('session', :t, :c, :n, CAST(:e AS vector), "
                    "coalesce((SELECT min(created_at) FROM chat_memory WHERE kind = 'turn' "
                    "AND thread_id = :t2), now()), now()) "
                    "ON CONFLICT (thread_id) WHERE kind = 'session' DO UPDATE SET "
                    "content = EXCLUDED.content, turns = EXCLUDED.turns, "
                    "embedding = EXCLUDED.embedding, updated_at = now()"
                ),
                {
                    "t": thread_id,
                    "t2": thread_id,
                    "c": summary,
                    "n": turns,
                    "e": _vec(vec) if vec else None,
                },
            )
            if vec is not None:
                await self.ensure_index(conn)

    async def embed_missing(self, limit: int = 1000) -> int:
        """Embed rows stored without an embedding (embedder was down, or a backfill)."""
        if self.embedder is None:
            return 0
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT id, content FROM chat_memory WHERE embedding IS NULL "
                        "ORDER BY id LIMIT :n"
                    ),
                    {"n": limit},
                )
            ).all()
        if not rows:
            return 0
        vectors = await self.embedder.embed_documents([r.content for r in rows])
        async with self.engine.begin() as conn:
            await self._check_dim(conn)
            await conn.execute(
                text("UPDATE chat_memory SET embedding = CAST(:e AS vector) WHERE id = :id"),
                [{"id": r.id, "e": _vec(v)} for r, v in zip(rows, vectors, strict=True)],
            )
            await self.ensure_index(conn)
        return len(rows)

    async def backfill_from_runs(self) -> int:
        """Store past chat runs (request + summary from the runs table) that are not stored yet."""
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT r.run_id, r.thread_id, r.intent, r.request, r.summary, "
                        "r.started_at FROM runs r WHERE r.trigger = 'chat' AND r.status = 'ok' "
                        "AND r.request IS NOT NULL AND r.summary IS NOT NULL AND NOT EXISTS "
                        "(SELECT 1 FROM chat_memory m WHERE m.run_id = r.run_id) "
                        "ORDER BY r.started_at"
                    )
                )
            ).all()
        n = 0
        for r in rows:
            got = await self.record_turn(
                thread_id=r.thread_id,
                run_id=r.run_id,
                user=r.request,
                assistant=r.summary,
                at=r.started_at,
                embed=False,
            )
            n += got is not None
        return n

    async def forget(self, *, thread_id: str | None = None, ids: list[int] | None = None) -> int:
        """Delete a whole session (turns and summary) or specific rows."""
        if not thread_id and not ids:
            raise ValueError("give a thread id or row ids")
        async with self.engine.begin() as conn:
            if thread_id:
                res = await conn.execute(
                    text("DELETE FROM chat_memory WHERE thread_id = :t"), {"t": thread_id}
                )
            else:
                res = await conn.execute(
                    text("DELETE FROM chat_memory WHERE id = ANY(:ids)"), {"ids": ids}
                )
            return res.rowcount or 0

    # --- reading ---

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: list[str] | None = None,
        thread_id: str | None = None,
        exclude_recent: tuple[str, int] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        exclude_intents: list[str] | None = None,
        strict: bool = True,
    ) -> list[Hit]:
        """Hybrid search. `exclude_recent=(thread, n)` skips that thread's last n turns (already
        in the conversation window). `strict` drops hits that are neither similar enough
        (min_similarity) nor a keyword match."""
        where, params = ["TRUE"], {}
        if kinds:
            where.append("kind = ANY(:kinds)")
            params["kinds"] = kinds
        if thread_id:
            where.append("thread_id = :thread")
            params["thread"] = thread_id
        if since:
            where.append("created_at >= :since")
            params["since"] = since
        if until:
            where.append("created_at < :until")
            params["until"] = until
        if exclude_intents:
            where.append("NOT (coalesce(intents, '[]'::jsonb) ?| CAST(:xi AS text[]))")
            params["xi"] = exclude_intents
        if exclude_recent:
            where.append(
                "id NOT IN (SELECT id FROM chat_memory WHERE kind = 'turn' AND thread_id = :xt "
                "ORDER BY id DESC LIMIT :xn)"
            )
            params["xt"], params["xn"] = exclude_recent
        cond = " AND ".join(where)
        pool = max(4 * k, 20)
        terms = query_terms(query)
        tsq = keyword_query(terms)
        qvec = None
        if self.embedder is not None and query.strip():
            try:
                qvec = await self.embedder.embed_query(query)
            except Exception as e:  # keyword search still works
                log.warning("chat memory: query embedding failed (%s); keyword search only", e)

        sims: dict[int, float] = {}
        vec_rank: dict[int, int] = {}
        kw_rank: dict[int, int] = {}
        async with self.engine.begin() as conn:
            if qvec is not None:
                n_emb = (
                    await conn.execute(
                        text("SELECT count(*) FROM chat_memory WHERE embedding IS NOT NULL")
                    )
                ).scalar_one()
                if n_emb:
                    lists = max(1, n_emb // 1000)
                    probes = max(1, min(self.settings.embeddings.index.probes, lists))
                    await conn.execute(text(f"SET LOCAL ivfflat.probes = {probes}"))
                    await conn.execute(text("SET LOCAL ivfflat.iterative_scan = relaxed_order"))
                    rows = await conn.execute(
                        text(
                            "SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS sim "
                            f"FROM chat_memory WHERE embedding IS NOT NULL AND {cond} "
                            "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :pool"
                        ),
                        {**params, "q": _vec(qvec), "pool": pool},
                    )
                    for rank, (rid, sim) in enumerate(rows):
                        sims[rid] = float(sim)
                        vec_rank[rid] = rank
            if tsq:
                rows = await conn.execute(
                    text(
                        "SELECT id FROM chat_memory, to_tsquery('english', :tsq) q "
                        f"WHERE tsv @@ q AND {cond} "
                        "ORDER BY ts_rank_cd(tsv, q) DESC, id DESC LIMIT :pool"
                    ),
                    {**params, "tsq": tsq, "pool": pool},
                )
                for rank, (rid,) in enumerate(rows):
                    kw_rank[rid] = rank
            ids = set(vec_rank) | set(kw_rank)
            if not ids:
                return []
            details = {
                r.id: r
                for r in await conn.execute(
                    text(
                        "SELECT id, kind, thread_id, content, created_at FROM chat_memory "
                        "WHERE id = ANY(:ids)"
                    ),
                    {"ids": list(ids)},
                )
            }
        need = max(1, (len(terms) + 1) // 2)  # at least half the content words
        hits: list[Hit] = []
        for rid in ids:
            row = details.get(rid)
            if row is None:
                continue
            kw = rid in kw_rank and terms_matched(terms, row.content) >= need
            sim = sims.get(rid)
            if strict and not kw and (sim is None or sim < self.cfg.min_similarity):
                continue
            score = 0.0
            if rid in vec_rank:
                score += 1 / (RRF_K + vec_rank[rid])
            if rid in kw_rank:
                score += 1 / (RRF_K + kw_rank[rid])
            hits.append(
                Hit(rid, row.kind, row.thread_id, row.content, row.created_at, sim, kw, score)
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    async def session_turns(self, thread_id: str, limit: int = 60) -> list[dict[str, Any]]:
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT * FROM (SELECT id, user_text, assistant_text, created_at "
                        "FROM chat_memory WHERE kind = 'turn' AND thread_id = :t "
                        "ORDER BY id DESC LIMIT :n) x ORDER BY id"
                    ),
                    {"t": thread_id, "n": limit},
                )
            ).all()
        return [
            {"id": r.id, "at": r.created_at, "user": r.user_text, "assistant": r.assistant_text}
            for r in rows
        ]

    async def sessions_to_summarize(self, limit: int = 20) -> list[tuple[str, int]]:
        """(thread, turns) of idle sessions whose summary is missing or out of date."""
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT t.thread_id, count(*) AS n FROM chat_memory t "
                        "WHERE t.kind = 'turn' GROUP BY t.thread_id "
                        "HAVING count(*) >= :min_turns AND max(t.created_at) < :idle "
                        "AND count(*) <> coalesce((SELECT s.turns FROM chat_memory s "
                        "WHERE s.kind = 'session' AND s.thread_id = t.thread_id), 0) "
                        "ORDER BY max(t.created_at) DESC LIMIT :n"
                    ),
                    {
                        "min_turns": self.cfg.session_min_turns,
                        "idle": datetime.now(UTC)
                        - timedelta(minutes=self.cfg.session_idle_minutes),
                        "n": limit,
                    },
                )
            ).all()
        return [(r.thread_id, r.n) for r in rows]

    async def stats(self) -> dict[str, Any]:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT count(*) FILTER (WHERE kind = 'turn') AS turns, "
                        "count(*) FILTER (WHERE kind = 'session') AS sessions, "
                        "count(DISTINCT thread_id) AS threads, "
                        "count(*) FILTER (WHERE embedding IS NULL) AS unembedded, "
                        "min(created_at) AS oldest, max(created_at) AS newest FROM chat_memory"
                    )
                )
            ).one()
            lists = await _index_lists(conn)
        return {
            "turns": row.turns,
            "session_summaries": row.sessions,
            "threads": row.threads,
            "unembedded": row.unembedded,
            "oldest": row.oldest.isoformat() if row.oldest else None,
            "newest": row.newest.isoformat() if row.newest else None,
            "ivf_lists": lists,
        }

    # --- index and embeddings ---

    async def ensure_index(self, conn) -> None:
        """Build the ivfflat index, or rebuild it when the right number of lists changes."""
        n = (
            await conn.execute(text("SELECT count(*) FROM chat_memory WHERE embedding IS NOT NULL"))
        ).scalar_one()
        if not n:
            return
        want = max(1, n // 1000)
        if await _index_lists(conn) == want:
            return
        await conn.execute(text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
        await conn.execute(
            text(
                f"CREATE INDEX {INDEX_NAME} ON chat_memory "
                f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {want})"
            )
        )

    async def _check_dim(self, conn) -> None:
        """If the embedding model's dimension changed, reset all embeddings (re-embedded later)."""
        if self._dim_checked or self.embedder is None:
            return
        row = (
            await conn.execute(
                text(
                    "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chat_memory'::regclass "
                    "AND attname = 'embedding'"
                )
            )
        ).first()
        have = int(row[0]) if row and row[0] and row[0] > 0 else None
        if have is not None and have != self.embedder.dim:
            log.warning(
                "chat memory: embedding dim %s -> %s; re-embedding", have, self.embedder.dim
            )
            await conn.execute(text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
            await conn.execute(
                text(
                    f"ALTER TABLE chat_memory ALTER COLUMN embedding TYPE "
                    f"vector({self.embedder.dim}) USING NULL::vector({self.embedder.dim})"
                )
            )
        self._dim_checked = True

    async def _embed_doc(self, content: str) -> list[float] | None:
        if self.embedder is None:
            return None
        try:
            return (await self.embedder.embed_documents([content]))[0]
        except Exception as e:  # stored without an embedding; embed_missing fixes it later
            log.warning("chat memory: embedding failed (%s); stored without one", e)
            return None


async def _index_lists(conn) -> int | None:
    row = (
        await conn.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"), {"n": INDEX_NAME}
        )
    ).first()
    if not row:
        return None
    m = re.search(r"lists\s*=\s*'?(\d+)", row[0])
    return int(m.group(1)) if m else None


def _json(v: Any) -> str:
    return json.dumps(v)


def store_from_deps() -> ChatStore:
    """A store built from the tool dependencies set at startup."""
    from app.tools import deps

    d = deps.deps()
    return ChatStore(deps.engine(), d.embedder, d.settings)
