from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from aimemoryos.memory.models import LifecycleStateEnum, MemoryTypeEnum
from aimemoryos.storage.faiss_store import FAISSStore
from aimemoryos.storage.orchestrator import StorageOrchestrator
from aimemoryos.utils.logger import get_logger

if TYPE_CHECKING:
    from aimemoryos.vector.embedder import Embedder

DEFAULT_LIFECYCLE = [LifecycleStateEnum.ACTIVE]


@dataclass(slots=True)
class VectorCandidate:
    memory_id: UUID
    score: float  # cosine similarity in [-1, 1]
    metadata: dict[str, Any]


class VectorRetriever:
    """Tenant-local vector search with metadata filters applied inside the index scan."""

    def __init__(self, faiss_store: FAISSStore, orchestrator: StorageOrchestrator, embedder: "Embedder"):
        self.faiss_store = faiss_store
        self.orchestrator = orchestrator
        self.embedder = embedder
        self._logger = get_logger(__name__, subsystem="retrieval.vector_retriever")

    async def search_async(
        self,
        *,
        query_embedding: list[float],
        top_k: int = 5,
        agent_id: str | None = None,
        memory_types: list[MemoryTypeEnum] | None = None,
        lifecycle_states: list[LifecycleStateEnum] | None = None,
        min_importance: float = 0.0,  # applied after hydration by the engine
    ) -> list[VectorCandidate]:
        if top_k <= 0:
            return []
        results = await self.faiss_store.search_async(
            query_embedding=query_embedding,
            top_k=top_k,
            agent_id=agent_id,
            memory_types=memory_types,
            lifecycle_states=lifecycle_states or DEFAULT_LIFECYCLE,
        )
        candidates: list[VectorCandidate] = []
        for result in results:
            try:
                candidate_id = UUID(str(result["metadata"].get("memory_id")))
            except (TypeError, ValueError):
                continue
            candidates.append(
                VectorCandidate(memory_id=candidate_id, score=float(result["score"]), metadata=result["metadata"])
            )
        return candidates

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        agent_id: str | None = None,
        memory_types: list[MemoryTypeEnum] | None = None,
        lifecycle_states: list[LifecycleStateEnum] | None = None,
        min_importance: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Convenience wrapper: embed a query string and return scored memories."""
        if not query or not query.strip():
            return []
        embeddings = await self.embedder.generate_embeddings([query])
        candidates = await self.search_async(
            query_embedding=embeddings[0].tolist(),
            top_k=top_k,
            agent_id=agent_id,
            memory_types=memory_types,
            lifecycle_states=lifecycle_states,
        )
        out: list[dict[str, Any]] = []
        for candidate in candidates:
            if candidate.score < score_threshold:
                continue
            memory = await asyncio.to_thread(self.orchestrator.retrieve_memory, candidate.memory_id)
            if memory.importance_score < min_importance:
                continue
            out.append(
                {
                    "score": candidate.score,
                    "metadata": {
                        "memory_id": str(memory.memory_id),
                        "content": memory.content,
                        "agent_id": memory.agent_id,
                        "memory_type": getattr(memory.memory_type, "value", memory.memory_type),
                    },
                }
            )
        return out

    def retrieve(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Synchronous wrapper for scripts (not usable inside a running event loop)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aretrieve(query, **kwargs))
        raise RuntimeError("Event loop already running; await aretrieve() instead")
