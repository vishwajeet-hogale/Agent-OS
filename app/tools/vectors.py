"""Resume vector index on pgvector with an IVF (ivfflat) index.

* `resumes.index` re-indexes only PDFs whose sha256 changed; removed files are dropped.
* The ivfflat index is (re)built after changes, with lists = max(1, rows // 1000) as pgvector
  recommends below 1M rows; probes are capped at lists, so recall stays exact while data is small.
* `resumes.search` runs a global nearest-neighbour query (which can use the index), then groups
  hits per resume variant.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from sqlalchemy import text

from app.registry.tools import ToolError, register_tool
from app.tools import deps
from app.tools.pdf import extract_text

INDEX_NAME = "ix_resume_chunks_embedding_ivf"
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


def chunk_text(t: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Paragraph-aware chunks of about `size` chars with some overlap."""
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > size:  # very long paragraph: hard split
            head, p = p[:size], p[size - overlap :]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if cur else ""
            cur = f"{tail}\n\n{p}" if tail else p
    if cur:
        chunks.append(cur)
    return chunks


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


async def _column_dim(conn) -> int | None:
    row = (
        await conn.execute(
            text(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'resume_chunks'::regclass "
                "AND attname = 'embedding'"
            )
        )
    ).first()
    return int(row[0]) if row and row[0] and row[0] > 0 else None


@register_tool(
    "resumes.index",
    "Index resume PDFs (only changed files are re-embedded)",
    "write",
)
async def index_resumes(folder: str | None = None) -> dict:
    d = deps.deps()
    root = Path(folder).expanduser() if folder else d.settings.paths.resumes
    if root is None or not root.is_dir():
        raise ToolError(f"resumes folder not found: {root} (set paths.resumes in config.yaml)")
    if d.embedder is None:
        raise ToolError("no embedder configured")
    files = sorted(root.glob("*.pdf"))
    added, updated, unchanged, failed = [], [], [], []
    async with deps.engine().begin() as conn:
        dim = await _column_dim(conn)
        if dim is not None and dim != d.embedder.dim:  # embedding model changed: start over
            await conn.execute(text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
            await conn.execute(text("DELETE FROM resume_docs"))
            await conn.execute(
                text(
                    f"ALTER TABLE resume_chunks ALTER COLUMN embedding TYPE vector({d.embedder.dim})"
                )
            )
        existing = {
            r.variant: (r.id, r.file_hash)
            for r in (await conn.execute(text("SELECT id, variant, file_hash FROM resume_docs")))
        }
        seen: set[str] = set()
        for f in files:
            variant = f.stem
            seen.add(variant)
            digest = file_sha256(f)
            if variant in existing and existing[variant][1] == digest:
                unchanged.append(variant)
                continue
            try:
                body = extract_text(f)
            except ToolError:
                failed.append(variant)
                continue
            chunks = chunk_text(body)
            if not chunks:
                failed.append(variant)
                continue
            vectors = await d.embedder.embed_documents(chunks)
            if variant in existing:
                doc_id = existing[variant][0]
                await conn.execute(
                    text("DELETE FROM resume_chunks WHERE doc_id = :id"), {"id": doc_id}
                )
                await conn.execute(
                    text(
                        "UPDATE resume_docs SET file_path=:p, file_hash=:h, text=:t, "
                        "indexed_at=now() WHERE id=:id"
                    ),
                    {"p": str(f), "h": digest, "t": body, "id": doc_id},
                )
                updated.append(variant)
            else:
                doc_id = (
                    await conn.execute(
                        text(
                            "INSERT INTO resume_docs (variant, file_path, file_hash, text) "
                            "VALUES (:v, :p, :h, :t) RETURNING id"
                        ),
                        {"v": variant, "p": str(f), "h": digest, "t": body},
                    )
                ).scalar_one()
                added.append(variant)
            await conn.execute(
                text(
                    "INSERT INTO resume_chunks (doc_id, chunk_index, text, embedding) "
                    "VALUES (:d, :i, :t, CAST(:e AS vector))"
                ),
                [
                    {"d": doc_id, "i": i, "t": c, "e": _vec(v)}
                    for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
                ],
            )
        removed = [v for v in existing if v not in seen]
        if removed:
            await conn.execute(
                text("DELETE FROM resume_docs WHERE variant = ANY(:v)"), {"v": removed}
            )
        changed = bool(added or updated or removed)
        has_index = (
            await conn.execute(
                text("SELECT 1 FROM pg_indexes WHERE indexname = :n"), {"n": INDEX_NAME}
            )
        ).first() is not None
        rows = (await conn.execute(text("SELECT count(*) FROM resume_chunks"))).scalar_one()
        lists = max(1, rows // 1000)
        if rows and (changed or not has_index):
            await conn.execute(text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
            await conn.execute(
                text(
                    f"CREATE INDEX {INDEX_NAME} ON resume_chunks "
                    f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})"
                )
            )
    return {
        "folder": str(root),
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged": len(unchanged),
        "failed": failed,
        "chunks": rows,
        "ivf_lists": lists,
    }


@register_tool("resumes.search", "Find resume variants most similar to a text", "read")
async def search_resumes(query: str, k_per_variant: int = 3, top_n: int = 80) -> list[dict]:
    d = deps.deps()
    if d.embedder is None:
        raise ToolError("no embedder configured")
    pieces = chunk_text(query, size=1500, overlap=0)[:4] or [query]
    vectors = [await d.embedder.embed_query(p) for p in pieces]
    per_variant: dict[str, dict] = {}
    async with deps.engine().begin() as conn:
        rows = (await conn.execute(text("SELECT count(*) FROM resume_chunks"))).scalar_one()
        lists = max(1, rows // 1000)
        probes = max(1, min(d.settings.embeddings.index.probes, lists))
        await conn.execute(text(f"SET LOCAL ivfflat.probes = {probes}"))
        for qv in vectors:
            hits = await conn.execute(
                text(
                    "SELECT d.variant, d.file_path, c.text, "
                    "1 - (c.embedding <=> CAST(:q AS vector)) AS sim "
                    "FROM resume_chunks c JOIN resume_docs d ON d.id = c.doc_id "
                    "ORDER BY c.embedding <=> CAST(:q AS vector) LIMIT :n"
                ),
                {"q": _vec(qv), "n": top_n},
            )
            for variant, path, chunk, sim in hits:
                v = per_variant.setdefault(
                    variant, {"variant": variant, "file_path": path, "sims": [], "chunks": {}}
                )
                v["sims"].append(float(sim))
                v["chunks"][chunk] = max(float(sim), v["chunks"].get(chunk, 0.0))
    out = []
    for v in per_variant.values():
        top = sorted(v["sims"], reverse=True)[: k_per_variant * len(vectors)]
        best = sorted(v["chunks"].items(), key=lambda kv: kv[1], reverse=True)[:k_per_variant]
        out.append(
            {
                "variant": v["variant"],
                "file_path": v["file_path"],
                "score": round(sum(top) / len(top), 4),
                "chunks": [c for c, _ in best],
            }
        )
    return sorted(out, key=lambda x: x["score"], reverse=True)


async def resume_text(variant: str) -> str | None:
    async with deps.engine().connect() as conn:
        return (
            await conn.execute(
                text("SELECT text FROM resume_docs WHERE variant = :v"), {"v": variant}
            )
        ).scalar_one_or_none()
