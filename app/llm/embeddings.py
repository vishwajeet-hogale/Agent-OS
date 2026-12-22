"""Embeddings through the active embeddings profile's OpenAI-compatible /embeddings endpoint."""

from __future__ import annotations

import asyncio

import httpx2

from app.config import EmbeddingProfile, Settings

BATCH = 16
MAX_INPUT_CHARS = 6000  # stay inside small embedding models' context


class EmbeddingError(Exception):
    pass


class Embedder:
    def __init__(self, settings: Settings, http_client: httpx2.AsyncClient | None = None) -> None:
        self.profile: EmbeddingProfile = settings.embeddings.profile
        self._http = http_client or httpx2.AsyncClient(timeout=120)
        self._sem = asyncio.Semaphore(1)

    @property
    def dim(self) -> int:
        return self.profile.dim

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed([self.profile.document_prefix + t for t in texts])

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([self.profile.query_prefix + text]))[0]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        url = self.profile.base_url.rstrip("/") + "/embeddings"
        headers = {"Authorization": f"Bearer {self.profile.api_key}"}
        for i in range(0, len(texts), BATCH):
            batch = [t[:MAX_INPUT_CHARS] for t in texts[i : i + BATCH]]
            async with self._sem:
                try:
                    r = await self._http.post(
                        url, json={"model": self.profile.model, "input": batch}, headers=headers
                    )
                except httpx2.HTTPError as e:
                    raise EmbeddingError(f"embeddings server unreachable: {e}") from e
            if r.status_code != 200:
                raise EmbeddingError(f"embeddings HTTP {r.status_code}: {r.text[:200]}")
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vecs = [d["embedding"] for d in data]
            if any(len(v) != self.dim for v in vecs):
                raise EmbeddingError(
                    f"embedding dim {len(vecs[0])} != configured {self.dim}; fix embeddings.dim"
                )
            out.extend(vecs)
        return out

    async def aclose(self) -> None:
        await self._http.aclose()
