"""Semantic memory. Postgres is the source of truth, and Chroma is an index of it that can be rebuilt.

A memory is committed to Postgres first and indexed afterwards. If indexing fails, ``indexed_at`` stays empty
and ``index_pending`` tries again later. Search results are read back from Postgres, filtered by workspace, so
a stale or shared index cannot leak or revive anything.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from itertools import groupby
from typing import Any
from urllib.parse import urlsplit

import chromadb
import httpx
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from sqlalchemy import Connection, Engine, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as upsert

from maw.db.models import Memory
from maw.jsontext import clean_text
from maw.memory.embeddings import Embeddings
from maw.schemas.memory import MemoryHit, NewMemory

BATCH = 100
_NAMESPACE = uuid.UUID("5a0a7d3c-3f0e-4c55-9a56-0f0c7a2f8a11")


def connect(url: str, timeout_s: float) -> ClientAPI:
    """A client that gives up after ``timeout_s``. By default a stuck server would freeze a run forever."""
    parts = urlsplit(url)
    httpx.get(f"{url.rstrip('/')}/api/v2/heartbeat", timeout=timeout_s).raise_for_status()
    client = chromadb.HttpClient(
        host=parts.hostname or "localhost",
        port=parts.port or (443 if parts.scheme == "https" else 80),
        ssl=parts.scheme == "https",
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    # Chroma has no public setting for this. A test with a server that never answers guards it.
    client._server._session.timeout = httpx.Timeout(timeout_s)  # type: ignore[attr-defined]
    return client


def memory_id(workspace_id: uuid.UUID, text: str) -> uuid.UUID:
    """The same for text that differs only in case or spacing, so saving it again changes nothing."""
    return uuid.uuid5(_NAMESPACE, f"{workspace_id}:{' '.join(text.casefold().split())}")


class ChromaMemory:
    """Implements ``SharedMemory``. Connects on first use, so Chroma may be down when a worker starts."""

    def __init__(
        self,
        engine: Engine,
        embeddings: Embeddings,
        *,
        url: str,
        timeout_s: float,
        top_k: int,
        min_similarity: float,
    ) -> None:
        self._engine = engine
        self._embeddings = embeddings
        self._url = url
        self._timeout_s = timeout_s
        self._top_k = top_k
        self._min_similarity = min_similarity
        self._client: ClientAPI | None = None

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        workspace = uuid.UUID(workspace_id)
        try:
            collection = self._connect().get_collection(self._collection(workspace), embedding_function=None)
        except NotFoundError:
            return []  # nothing was saved in this workspace yet
        found = collection.query(
            query_embeddings=self._embeddings.embed([query]),  # type: ignore[arg-type]
            n_results=self._top_k,
            include=["distances"],
        )
        distances = found["distances"]
        assert distances is not None  # noqa: S101 - requested above
        ids = [
            uuid.UUID(id_)
            for id_, distance in zip(found["ids"][0], distances[0], strict=True)
            if 1 - distance >= self._min_similarity
        ]
        with self._engine.connect() as conn:
            rows = conn.execute(
                select(Memory.id, Memory.kind, Memory.text).where(
                    Memory.id.in_(ids), Memory.workspace_id == workspace
                )
            )
            by_id = {row.id: MemoryHit(id=row.id, kind=row.kind, text=row.text) for row in rows}
        return [by_id[id_] for id_ in ids if id_ in by_id]

    def save(
        self,
        workspace_id: str,
        run_id: str,
        memories: Sequence[NewMemory],
        *,
        fence: Callable[[Connection], object],
    ) -> None:
        workspace = uuid.UUID(workspace_id)
        rows = {
            memory_id(workspace, text): {
                "workspace_id": workspace,
                "source_run_id": uuid.UUID(run_id),
                "kind": memory.kind,
                "text": text,
                "confidence": memory.confidence,
            }
            for memory in memories
            if (text := clean_text(memory.text).strip())
        }
        if not rows:
            return
        with self._engine.begin() as conn:
            fence(conn)
            conn.execute(
                upsert(Memory)
                .values([{"id": id_, **row} for id_, row in rows.items()])
                .on_conflict_do_nothing()
            )
        self._index(Memory.id.in_(rows))

    def index_pending(self) -> int:
        return self._index()

    def rebuild(self) -> int:
        """Index everything again, for example after Chroma lost its data."""
        with self._engine.begin() as conn:
            conn.execute(update(Memory).values(indexed_at=None))
        total = 0
        while done := self._index():
            total += done
        return total

    def _index(self, *only: Any) -> int:
        """Safe to run twice or at the same time as another worker: writing a vector again changes nothing."""
        version = self._embeddings.version
        with self._engine.connect() as conn:
            rows = conn.execute(
                select(Memory.id, Memory.workspace_id, Memory.kind, Memory.text)
                # A new embedding model makes every row pending, so the index moves over by itself.
                .where(or_(Memory.indexed_at.is_(None), Memory.embedding_version != version), *only)
                .order_by(Memory.workspace_id, Memory.created_at)
                .limit(BATCH)
            ).all()
        for workspace, group in groupby(rows, key=lambda row: row.workspace_id):
            batch = list(group)
            collection = self._connect().get_or_create_collection(
                self._collection(workspace),
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            collection.upsert(
                ids=[str(row.id) for row in batch],
                embeddings=self._embeddings.embed([row.text for row in batch]),  # type: ignore[arg-type]
            )
            with self._engine.begin() as conn:
                conn.execute(
                    update(Memory)
                    .where(Memory.id.in_([row.id for row in batch]))
                    .values(indexed_at=func.now(), embedding_version=version)
                )
        return len(rows)

    def _collection(self, workspace: uuid.UUID) -> str:
        return f"maw-{workspace.hex}-{self._embeddings.version}"

    def _connect(self) -> ClientAPI:
        if self._client is None:
            self._client = connect(self._url, self._timeout_s)
        return self._client
