from __future__ import annotations

from typing import Any

from aimemoryos.agents.memory_client import MemoryClient
from aimemoryos.core.runtime import build_runtime


class Memory:
    """
    Small convenience facade over MemoryClient for one tenant.

    For facts, hypotheses, contradictions and check(), use MemoryClient
    (available as memory.client).
    """

    def __init__(
        self,
        *,
        tenant_id: str | None = None,
        chunk_size: int = 300,
        overlap: int = 50,
        min_chunk_size: int = 10,
        **runtime_kwargs: Any,
    ):
        runtime = build_runtime(
            tenant_id=tenant_id,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_size=min_chunk_size,
            **runtime_kwargs,
        )
        self.client = MemoryClient(runtime=runtime)

    async def save(self, *, document_id: str, content: str, title: str | None = None) -> dict[str, Any]:
        """Ingest a document. Saving the same content twice is detected as a duplicate."""
        result = await self.client.ingest(content=content, document_id=document_id, title=title)
        return {
            "ingestion_id": str(result.ingestion_id),
            "document_id": result.document_id,
            "memory_ids": [str(m) for m in result.memory_ids],
            "total_chunks": result.chunks_created,
            "duplicate_detected": result.duplicate_detected,
            "duplicate_of": result.duplicate_of,
        }

    async def retrieve(self, *, query: str, top_k: int = 10, min_relevance: float = 0.0, score_threshold: float | None = None) -> list[dict[str, Any]]:
        """Most relevant chunks for a query. score is the calibrated relevance (0..1)."""
        if score_threshold is not None:
            min_relevance = score_threshold
        result = await self.client.retrieve(query=query, top_k=top_k, min_relevance=min_relevance)

        out: list[dict[str, Any]] = []
        for mem_res in result.raw_result.memories:
            trace = mem_res.trace
            score = (trace.relevance if trace.relevance is not None else trace.final_score) if trace is not None else 0.0
            memory = mem_res.memory
            metadata = {
                "memory_id": str(memory.memory_id),
                "content": memory.content,
                "agent_id": memory.agent_id,
                "memory_type": str(getattr(memory.memory_type, "value", memory.memory_type)),
            }
            for key in ("document_id", "title", "source", "chunk_index"):
                if key in (memory.metadata or {}):
                    metadata[key] = memory.metadata[key]
            out.append({"score": score, "metadata": metadata})
        return out

    async def snapshot(self, *args: Any, **kwargs: Any) -> Any:
        """Export the event log to a portable snapshot file."""
        return await self.client.snapshot(*args, **kwargs)

    async def forget(self, *args: Any, **kwargs: Any) -> None:
        """Remove a memory from every store."""
        return await self.client.forget(*args, **kwargs)

    def close(self) -> None:
        self.client.close()
