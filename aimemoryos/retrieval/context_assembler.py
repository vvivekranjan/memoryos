from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aimemoryos.retrieval.engine import MemoryResult, RetrievalTrace


@dataclass(slots=True)
class ContextBlock:
    """Prompt-ready retrieval payload. Deterministic; no retrieval or storage calls."""

    query: str
    memories: list["ContextMemory"]
    combined_context: str
    token_estimate: int
    retrieval_summary: dict


@dataclass(slots=True)
class ContextMemory:
    """Prompt-ready memory with the citation an AI needs to reference it."""

    memory_id: str
    content: str
    memory_type: str
    importance_score: float
    created_at: str
    trace: "RetrievalTrace" | None = None
    source: str | None = None
    relevance: float | None = None
    provenance: str | None = None


def describe_source(memory: Any) -> str | None:
    """Human-readable citation: 'Price list 2026.pdf, part 3'."""
    meta = getattr(memory, "metadata", None) or {}
    label = meta.get("title") or meta.get("source") or meta.get("document_id")
    if not label:
        return None
    chunk = meta.get("chunk_index")
    return f"{label}, part {int(chunk) + 1}" if isinstance(chunk, int) else str(label)


class ContextAssembler:
    """
    Pure transformation layer.

    assemble() keeps the ranking produced by the retrieval engine (which is
    already calibrated) and only removes near-duplicate passages, which
    happen when overlapping chunks or re-uploaded files say the same thing.
    """

    def assemble(
        self,
        *,
        query: str,
        results: list["MemoryResult"],
        include_trace: bool = True,
    ) -> list["MemoryResult"]:
        seen: set[str] = set()
        ordered: list[MemoryResult] = []
        for result in results:
            fingerprint = " ".join(result.memory.content.lower().split())[:200]
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            ordered.append(result if include_trace else replace(result, trace=None))
        return ordered

    @staticmethod
    def _enum_value(value: Any) -> str:
        return value.value if isinstance(value, Enum) else str(value)

    def build_context_block(
        self,
        *,
        query: str,
        results: list["MemoryResult"],
        max_memories: int = 10,
        include_trace: bool = True,
    ) -> ContextBlock:
        assembled = self.assemble(query=query, results=results, include_trace=include_trace)[:max_memories]

        context_memories: list[ContextMemory] = []
        parts: list[str] = []
        for index, result in enumerate(assembled, start=1):
            memory = result.memory
            trace = result.trace
            source = describe_source(memory)
            relevance = getattr(trace, "relevance", None) if trace is not None else None
            header = f"[Memory {index} | id={memory.memory_id}"
            if source:
                header += f" | source={source}"
            if relevance is not None:
                header += f" | relevance={relevance:.2f}"
            header += "]"
            parts.append(f"{header}\n{memory.content.strip()}")
            context_memories.append(
                ContextMemory(
                    memory_id=str(memory.memory_id),
                    content=memory.content,
                    memory_type=self._enum_value(memory.memory_type),
                    importance_score=memory.importance_score,
                    created_at=memory.created_at.isoformat(),
                    trace=trace if include_trace else None,
                    source=source,
                    relevance=relevance,
                    provenance=self._enum_value(memory.provenance),
                )
            )

        combined = "\n\n".join(parts)
        token_estimate = self._estimate_tokens(combined)
        retrievers: set[str] = set()
        for r in assembled:
            if r.trace is not None:
                retrievers.update(r.trace.retrieved_by)
        return ContextBlock(
            query=query,
            memories=context_memories,
            combined_context=combined,
            token_estimate=token_estimate,
            retrieval_summary={
                "query": query,
                "results_count": len(context_memories),
                "token_estimate": token_estimate,
                "retrievers_used": sorted(retrievers),
            },
        )

    @staticmethod
    def _ensure_utc_datetime(value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, int(len(text) / 4)) if text else 0
