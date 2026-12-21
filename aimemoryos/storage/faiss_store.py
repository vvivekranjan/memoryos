from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Protocol, TypedDict
from uuid import UUID

import faiss
import numpy as np

from aimemoryos.core.config import config
from aimemoryos.core.exceptions import (
    IndexNotInitialisedError,
    VectorDimensionError,
    VectorStoreError,
)
from aimemoryos.memory.models import LifecycleStateEnum, MemoryTypeEnum

DEFAULT_DIMENSION = config.default_dimension
VECTOR_DIMENSION = DEFAULT_DIMENSION  # backwards-compatible alias
FAISS_ROOT = Path(config.data_dir) / "faiss"
INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class VectorStore(Protocol):
    def initialise(self) -> None: ...
    def add_embedding(self, *, embedding: list[float], memory_id: UUID, **kwargs: Any) -> int: ...
    def remove_embedding(self, *, memory_id: UUID) -> bool: ...
    def persist(self) -> None: ...
    def load(self) -> None: ...


def normalise_embedding(embedding: Iterable[float], dimension: int = VECTOR_DIMENSION) -> np.ndarray:
    """Converts an embedding to a float32 unit vector of shape (1, dimension)."""

    array = np.asarray(embedding, dtype=np.float32)

    if array.ndim != 1:
        raise VectorDimensionError("Embedding must be 1-dimensional")

    if len(array) != dimension:
        raise VectorDimensionError(f"Expected dimension={dimension}, got={len(array)}")

    norm = np.linalg.norm(array)
    if norm == 0:
        raise VectorDimensionError("Zero-norm embedding")

    return (array / norm).reshape(1, -1)


def uuid_to_int64(value: UUID) -> int:
    """FAISS requires int64 IDs."""
    return value.int % (1 << 63)


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


class SearchResult(TypedDict):
    vector_id: int
    score: float
    metadata: dict[str, Any]


def _atomic_write_bytes(path: Path, write) -> None:
    """Write to a temp file then rename, so a crash never leaves a torn file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


class FAISSStore:
    """
    Persistent exact (flat, inner-product) vector index with metadata.

    Vectors are unit-normalised, so scores are cosine similarities in [-1, 1].
    All public methods are thread-safe. Callers must call persist() after a
    batch of writes; the orchestrator does this once per ingested document.
    The index is a cache: DuckDB keeps every embedding, so the index can be
    rebuilt with rebuild() if it is lost or out of date.
    """

    def __init__(self, root_path: Path = FAISS_ROOT, dimension: int = DEFAULT_DIMENSION):
        self.root_path = Path(root_path)
        self.dimension = int(dimension)
        self.index: faiss.IndexIDMap | None = None
        self.metadata: dict[int, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._dirty = False

    @property
    def index_path(self) -> Path:
        return self.root_path / INDEX_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.root_path / METADATA_FILENAME

    def _empty_index(self) -> faiss.IndexIDMap:
        return faiss.IndexIDMap(faiss.IndexFlatIP(self.dimension))

    def initialise(self) -> None:
        """Loads the persisted index and metadata, or creates an empty index."""
        with self._lock:
            self.root_path.mkdir(parents=True, exist_ok=True)

            if self.index_path.exists() and self.metadata_path.exists():
                index = faiss.read_index(str(self.index_path))
                if index.d != self.dimension:
                    raise VectorDimensionError(
                        f"Index on disk has dimension {index.d}, embedder produces {self.dimension}. "
                        "Rebuild the index after changing the embedding model."
                    )
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.index = index
                self.metadata = {int(k): v for k, v in raw.items()}
            else:
                self.index = self._empty_index()
                self.metadata = {}
            self._dirty = False

    def load(self) -> None:
        self.initialise()

    def _require_index(self) -> faiss.IndexIDMap:
        if self.index is None:
            raise IndexNotInitialisedError("Call load() or initialise() first")
        return self.index

    def persist(self) -> None:
        """Atomically persists index and metadata to disk."""
        with self._lock:
            index = self._require_index()
            self.root_path.mkdir(parents=True, exist_ok=True)
            try:
                _atomic_write_bytes(self.index_path, lambda p: faiss.write_index(index, str(p)))
                payload = json.dumps({str(k): v for k, v in self.metadata.items()}, ensure_ascii=True)
                _atomic_write_bytes(self.metadata_path, lambda p: p.write_text(payload, encoding="utf-8"))
            except Exception as exc:
                raise VectorStoreError(f"Failed to persist FAISS index: {exc}") from exc
            self._dirty = False

    def persist_if_dirty(self) -> None:
        with self._lock:
            if self._dirty:
                self.persist()

    def add_embedding(
        self,
        *,
        embedding: Iterable[float],
        memory_id: UUID,
        agent_id: str | None = None,
        memory_type: MemoryTypeEnum | str | None = None,
        lifecycle_state: LifecycleStateEnum | str = LifecycleStateEnum.ACTIVE,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Inserts one embedding. Idempotent per memory_id."""
        if memory_id is None:
            raise VectorStoreError("memory_id is required")

        vector = normalise_embedding(embedding, self.dimension)
        vector_id = uuid_to_int64(memory_id)

        with self._lock:
            index = self._require_index()
            if vector_id in self.metadata:
                return vector_id
            index.add_with_ids(vector, np.array([vector_id], dtype=np.int64))
            self.metadata[vector_id] = {
                **(metadata or {}),
                "memory_id": str(memory_id),
                "agent_id": agent_id,
                "memory_type": _enum_value(memory_type),
                "lifecycle_state": _enum_value(lifecycle_state),
            }
            self._dirty = True
            return vector_id

    def add_embeddings(
        self,
        *,
        embeddings: list[list[float]] | np.ndarray,
        memory_ids: list[UUID],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Batch insert. Metadata dicts should carry agent_id, memory_type, lifecycle_state."""
        if len(memory_ids) != len(embeddings):
            raise VectorStoreError("memory_ids length must match embeddings length")
        if metadatas is not None and len(metadatas) != len(embeddings):
            raise VectorStoreError("metadatas length must match embeddings length")

        ids: list[int] = []
        for i, (emb, mid) in enumerate(zip(embeddings, memory_ids)):
            meta = dict(metadatas[i]) if metadatas is not None else {}
            ids.append(
                self.add_embedding(
                    embedding=emb,
                    memory_id=mid,
                    agent_id=meta.pop("agent_id", None),
                    memory_type=meta.pop("memory_type", None),
                    lifecycle_state=meta.pop("lifecycle_state", LifecycleStateEnum.ACTIVE),
                    metadata=meta,
                )
            )
        return ids

    def remove_embedding(self, *, memory_id: UUID) -> bool:
        """Removes a vector. Returns True if it existed."""
        vector_id = uuid_to_int64(memory_id)
        with self._lock:
            index = self._require_index()
            removed = index.remove_ids(np.array([vector_id], dtype=np.int64))
            existed = self.metadata.pop(vector_id, None) is not None
            if removed or existed:
                self._dirty = True
            return bool(removed) or existed

    def contains(self, memory_id: UUID) -> bool:
        with self._lock:
            return uuid_to_int64(memory_id) in self.metadata

    def update_lifecycle_state(self, *, memory_id: UUID, new_state: LifecycleStateEnum | str) -> None:
        vector_id = uuid_to_int64(memory_id)
        with self._lock:
            if vector_id not in self.metadata:
                raise KeyError(f"vector_id {vector_id} not found")
            self.metadata[vector_id]["lifecycle_state"] = _enum_value(new_state)
            self._dirty = True

    def search(
        self,
        *,
        query_embedding: Iterable[float],
        top_k: int = 10,
        lifecycle_states: list[LifecycleStateEnum | str] | None = None,
        agent_id: str | None = None,
        memory_types: list[MemoryTypeEnum | str] | None = None,
    ) -> list[SearchResult]:
        """
        Exact top_k search with metadata filters.

        Filters are applied while searching: the candidate window doubles
        until top_k matches are found or the whole index has been scanned, so
        a filter never silently returns fewer results than exist.
        """
        if top_k <= 0:
            return []

        query = normalise_embedding(query_embedding, self.dimension)
        allowed_states = {str(_enum_value(s)) for s in lifecycle_states} if lifecycle_states else None
        allowed_types = {str(_enum_value(t)) for t in memory_types} if memory_types else None

        def _match(meta: dict[str, Any]) -> bool:
            if allowed_states is not None and meta.get("lifecycle_state") not in allowed_states:
                return False
            if allowed_types is not None and meta.get("memory_type") not in allowed_types:
                return False
            if agent_id is not None and meta.get("agent_id") != agent_id:
                return False
            return True

        with self._lock:
            index = self._require_index()
            total = int(index.ntotal)
            if total == 0:
                return []

            window = min(total, max(top_k * 4, 32))
            while True:
                distances, ids = index.search(query, window)
                results: list[SearchResult] = []
                for score, vector_id in zip(distances[0], ids[0]):
                    if vector_id < 0:
                        continue
                    meta = self.metadata.get(int(vector_id))
                    if meta is None or not _match(meta):
                        continue
                    results.append(SearchResult(vector_id=int(vector_id), score=float(score), metadata=dict(meta)))
                    if len(results) >= top_k:
                        return results
                if window >= total:
                    return results
                window = min(total, window * 2)

    async def search_async(self, **kwargs: Any) -> list[SearchResult]:
        return await asyncio.to_thread(self.search, **kwargs)

    async def add_embedding_async(self, **kwargs: Any) -> int:
        return await asyncio.to_thread(self.add_embedding, **kwargs)

    async def add_embeddings_async(self, **kwargs: Any) -> list[int]:
        return await asyncio.to_thread(self.add_embeddings, **kwargs)

    def clear(self) -> None:
        """Empties the index in memory. Call persist() to write the empty state."""
        with self._lock:
            self.index = self._empty_index()
            self.metadata = {}
            self._dirty = True

    def rebuild(
        self,
        rows: Iterable[tuple[UUID, Iterable[float], dict[str, Any]]],
    ) -> int:
        """Replaces the index with the given (memory_id, embedding, metadata) rows and persists it."""
        with self._lock:
            self.clear()
            count = 0
            for memory_id, embedding, meta in rows:
                meta = dict(meta)
                self.add_embedding(
                    embedding=embedding,
                    memory_id=memory_id,
                    agent_id=meta.pop("agent_id", None),
                    memory_type=meta.pop("memory_type", None),
                    lifecycle_state=meta.pop("lifecycle_state", LifecycleStateEnum.ACTIVE),
                    metadata=meta,
                )
                count += 1
            self.persist()
            return count

    def ids(self) -> set[str]:
        with self._lock:
            return {m["memory_id"] for m in self.metadata.values() if m.get("memory_id")}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_vectors": len(self.metadata),
                "index": int(self.index.ntotal) if self.index is not None else 0,
                "dimension": self.dimension,
                "unsaved_changes": self._dirty,
            }
