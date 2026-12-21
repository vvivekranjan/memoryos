from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

import numpy as np

from aimemoryos.core.config import config
from aimemoryos.core.exceptions import EmptyQueryError, RetrievalValidationError
from aimemoryos.graph.ontology import FalkorDBStore
from aimemoryos.graph.traversal import bfs_traversal
from aimemoryos.memory.models import BaseMemory, LifecycleStateEnum, MemoryTypeEnum
from aimemoryos.retrieval.context_assembler import ContextAssembler
from aimemoryos.retrieval.lexical import LexicalRetriever
from aimemoryos.retrieval.reranker import Reranker
from aimemoryos.retrieval.vector_retriever import VectorCandidate, VectorRetriever

logger = logging.getLogger(__name__)


# ============================================================
# RESULT TYPES
# ============================================================


@dataclass(slots=True)
class RetrievalTrace:
    """
    Why a memory was returned.

    relevance is the single calibrated score in [0, 1] callers should use:
    the cross-encoder probability when re-ranking ran, otherwise the cosine
    similarity. final_score equals relevance (kept for compatibility).
    """

    memory_id: UUID
    final_score: float
    retrieved_by: list[str]
    vector_rank: int | None = None
    graph_rank: int | None = None
    temporal_rank: int | None = None
    importance_score: float = 0.0
    recency_boost: float = 0.0
    activation_boost: float = 0.0
    graph_path: list[str] | None = None
    provenance: str = "OBSERVED"
    provenance_confidence: float = 1.0
    lexical_rank: int | None = None
    vector_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None
    fused_score: float = 0.0
    relevance: float = 0.0


@dataclass(slots=True)
class MemoryResult:
    memory: BaseMemory
    trace: RetrievalTrace


@dataclass(slots=True)
class RetrieveResult:
    memories: list[MemoryResult]
    cache_hit: bool
    latency_ms: float
    retrievers_used: list[str]
    reranked: bool = False


@dataclass(slots=True)
class RetrieverContribution:
    retriever: str
    rank: int
    raw_score: float
    rrf_contribution: float


@dataclass(slots=True)
class RetrievalCandidate:
    memory_id: UUID
    content: str
    memory_type: MemoryTypeEnum
    final_score: float
    trace: RetrievalTrace


class MemoryStore(Protocol):
    async def get_memories_by_ids(self, *, memory_ids: list[UUID], agent_id: str | None = None) -> list[BaseMemory]: ...


@dataclass(slots=True)
class _Candidate:
    memory_id: str
    ranks: dict[str, int] = field(default_factory=dict)
    vector_score: float | None = None
    lexical_score: float | None = None
    graph_path: list[str] | None = None
    fused: float = 0.0


def _value(x: Any) -> str:
    return x.value if hasattr(x, "value") else str(x)


# ============================================================
# ENGINE
# ============================================================


class RetrievalEngine:
    """
    Hybrid retrieval for one tenant.

    1. Vector search (meaning) and BM25 (exact words, names, numbers) run
       over the same filters.
    2. Their rankings are merged with weighted Reciprocal Rank Fusion.
    3. Optional graph expansion adds linked memories.
    4. A cross-encoder re-scores the top candidates; its probability is the
       relevance. Without a re-ranker, cosine similarity is the relevance.
    5. Results below min_relevance are dropped, so "no good evidence"
       returns an empty list instead of the least-bad guesses.
    """

    _GRAPH_ENABLED: bool = True
    _CANDIDATE_POOL_MULTIPLIER: int = 4
    _CANDIDATE_POOL_MAX: int = 100

    def __init__(
        self,
        *,
        vector_retriever: VectorRetriever,
        memory_store: MemoryStore,
        context_assembler: ContextAssembler,
        graph_store: FalkorDBStore | None = None,
        lexical_retriever: LexicalRetriever | None = None,
        reranker: Reranker | None = None,
        rerank_candidates: int | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.vector_retriever = vector_retriever
        self.memory_store = memory_store
        self.context_assembler = context_assembler
        self.graph_store = graph_store
        self.lexical_retriever = lexical_retriever
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates or config.rerank_candidates
        self.weights = weights or {
            "vector": config.vector_weight,
            "lexical": config.lexical_weight,
            "graph": config.graph_weight,
        }

    # ──────────────────────────────────────────────────────
    # PUBLIC
    # ──────────────────────────────────────────────────────

    async def retrieve(
        self,
        *,
        query: str,
        query_embedding: list[float],
        agent_id: str | None = None,
        top_k: int = 10,
        memory_types: list[MemoryTypeEnum] | None = None,
        lifecycle_states: list[LifecycleStateEnum] | None = None,
        min_importance: float = 0.0,
        min_relevance: float = 0.0,
        include_trace: bool = True,
        session_id: UUID | None = None,
        rerank: bool | None = None,
    ) -> RetrieveResult:
        started = time.perf_counter()
        self._validate_inputs(query=query, top_k=top_k, min_importance=min_importance, min_relevance=min_relevance)

        states = lifecycle_states or [LifecycleStateEnum.ACTIVE]
        state_values = {_value(s) for s in states}
        type_values = {_value(t) for t in memory_types} if memory_types else None
        use_reranker = self.reranker is not None and (rerank is None or rerank)
        pool = min(
            self._CANDIDATE_POOL_MAX,
            max(top_k * self._CANDIDATE_POOL_MULTIPLIER, self.rerank_candidates if use_reranker else 0),
        )

        candidates: dict[str, _Candidate] = {}
        retrievers_used: list[str] = []

        # 1a. vector
        vector_hits: list[VectorCandidate] = await self.vector_retriever.search_async(
            query_embedding=query_embedding,
            top_k=pool,
            agent_id=agent_id,
            memory_types=memory_types,
            lifecycle_states=states,
        )
        if vector_hits:
            retrievers_used.append("vector")
        for rank, hit in enumerate(vector_hits, start=1):
            c = candidates.setdefault(str(hit.memory_id), _Candidate(str(hit.memory_id)))
            c.ranks["vector"] = rank
            c.vector_score = hit.score

        # 1b. lexical (indexes ACTIVE memories only)
        if self.lexical_retriever is not None and state_values == {LifecycleStateEnum.ACTIVE.value}:
            lexical_hits = await asyncio.to_thread(
                self.lexical_retriever.search, query, pool, agent_id=agent_id, memory_types=type_values
            )
            if lexical_hits:
                retrievers_used.append("lexical")
            for rank, hit in enumerate(lexical_hits, start=1):
                c = candidates.setdefault(hit.memory_id, _Candidate(hit.memory_id))
                c.ranks["lexical"] = rank
                c.lexical_score = hit.score

        if not candidates:
            return RetrieveResult([], False, self._elapsed(started), retrievers_used)

        # 2. fuse
        self._fuse(candidates)
        ordered = sorted(candidates.values(), key=lambda c: c.fused, reverse=True)
        limit = self.rerank_candidates if use_reranker else pool
        ordered = ordered[: max(limit, top_k)]

        # 3. hydrate + filter
        memories = await self._hydrate([c.memory_id for c in ordered], agent_id)
        kept: list[tuple[_Candidate, BaseMemory]] = []
        for c in ordered:
            memory = memories.get(c.memory_id)
            if memory is None or not self._passes(memory, type_values, state_values, min_importance):
                continue
            kept.append((c, memory))

        # 4. graph expansion
        if self._GRAPH_ENABLED and self.graph_store is not None and kept:
            extra = await self._expand_graph(kept, agent_id, type_values, state_values, min_importance, top_k)
            if extra:
                retrievers_used.append("graph")
                for c, m in extra:
                    candidates[c.memory_id] = c
                self._fuse({c.memory_id: c for c, _ in kept + extra})
                kept = sorted(kept + extra, key=lambda cm: cm[0].fused, reverse=True)

        if not kept:
            return RetrieveResult([], False, self._elapsed(started), retrievers_used)

        # 5. relevance
        await self._fill_missing_cosine(kept, query_embedding)
        rerank_scores: list[float] | None = None
        if use_reranker:
            try:
                rerank_scores = await self.reranker.score(query, [m.content for _, m in kept])  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning("retrieval | re-ranking skipped (%s); using fusion ranking", exc)
                rerank_scores = None

        results: list[MemoryResult] = []
        for i, (c, memory) in enumerate(kept):
            cosine = max(0.0, c.vector_score or 0.0)
            ce = rerank_scores[i] if rerank_scores is not None else None
            relevance = ce if ce is not None else cosine
            if relevance < min_relevance:
                continue
            trace = RetrievalTrace(
                memory_id=memory.memory_id,
                final_score=relevance,
                retrieved_by=sorted(c.ranks),
                vector_rank=c.ranks.get("vector"),
                lexical_rank=c.ranks.get("lexical"),
                graph_rank=c.ranks.get("graph"),
                importance_score=memory.importance_score,
                graph_path=c.graph_path,
                provenance=_value(memory.provenance),
                provenance_confidence=memory.provenance_confidence,
                vector_score=c.vector_score,
                lexical_score=c.lexical_score,
                rerank_score=ce,
                fused_score=c.fused,
                relevance=relevance,
            )
            results.append(MemoryResult(memory=memory, trace=trace))

        results.sort(key=lambda r: (r.trace.relevance, r.trace.fused_score), reverse=True)
        assembled = self.context_assembler.assemble(query=query, results=results, include_trace=include_trace)
        final = assembled[:top_k]

        touch = getattr(self.memory_store, "touch_many", None)
        if touch is not None and final:
            try:
                await asyncio.to_thread(touch, [r.memory.memory_id for r in final])
            except Exception:
                logger.debug("retrieval | access metadata update failed", exc_info=True)

        return RetrieveResult(
            memories=final,
            cache_hit=False,
            latency_ms=self._elapsed(started),
            retrievers_used=retrievers_used,
            reranked=rerank_scores is not None,
        )

    # ──────────────────────────────────────────────────────
    # internals
    # ──────────────────────────────────────────────────────

    def _fuse(self, candidates: dict[str, _Candidate]) -> None:
        from aimemoryos.retrieval.fusion import calculate_rrf_score

        for c in candidates.values():
            c.fused = calculate_rrf_score(ranks=c.ranks, weights=self.weights)

    async def _hydrate(self, memory_ids: list[str], agent_id: str | None) -> dict[str, BaseMemory]:
        memories = await self.memory_store.get_memories_by_ids(
            memory_ids=[UUID(m) for m in memory_ids], agent_id=agent_id
        )
        return {str(m.memory_id): m for m in memories}

    @staticmethod
    def _passes(
        memory: BaseMemory,
        type_values: set[str] | None,
        state_values: set[str],
        min_importance: float,
    ) -> bool:
        if type_values and _value(memory.memory_type) not in type_values:
            return False
        if _value(memory.lifecycle_state) not in state_values:
            return False
        return memory.importance_score >= min_importance

    async def _fill_missing_cosine(self, kept: list[tuple[_Candidate, BaseMemory]], query_embedding: list[float]) -> None:
        missing = [c.memory_id for c, _ in kept if c.vector_score is None]
        if not missing:
            return
        getter = getattr(self.memory_store, "get_embeddings", None)
        if getter is None:
            return
        vectors = await asyncio.to_thread(getter, missing)
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        for c, _ in kept:
            vec = vectors.get(c.memory_id)
            if c.vector_score is None and vec is not None:
                v = np.asarray(vec, dtype=np.float32)
                c.vector_score = float(np.dot(q, v) / (q_norm * (float(np.linalg.norm(v)) or 1.0)))

    async def _expand_graph(
        self,
        kept: list[tuple[_Candidate, BaseMemory]],
        agent_id: str | None,
        type_values: set[str] | None,
        state_values: set[str],
        min_importance: float,
        top_k: int,
    ) -> list[tuple[_Candidate, BaseMemory]]:
        seeds = [c.memory_id for c, _ in kept[:3]]
        try:
            traversed = await bfs_traversal(store=self.graph_store, seeds=seeds, max_hops=2, limit=max(10, top_k * 4))
        except Exception:
            logger.warning("retrieval | graph expansion failed", exc_info=True)
            return []
        known = {c.memory_id for c, _ in kept}
        neighbours: dict[str, list[str]] = {}
        for edge in traversed or []:
            target, source = str(edge.get("end_id") or ""), str(edge.get("start_id") or "")
            if target and target not in known and target not in neighbours:
                neighbours[target] = [source, target]
        if not neighbours:
            return []
        valid: dict[str, list[str]] = {}
        for mid, path in neighbours.items():
            try:
                UUID(mid)
                valid[mid] = path
            except ValueError:
                continue
        memories = await self._hydrate(list(valid), agent_id)
        out: list[tuple[_Candidate, BaseMemory]] = []
        for rank, (mid, path) in enumerate(valid.items(), start=1):
            memory = memories.get(mid)
            if memory is None or not self._passes(memory, type_values, state_values, min_importance):
                continue
            out.append((_Candidate(mid, ranks={"graph": rank}, graph_path=path), memory))
        return out

    @staticmethod
    def _elapsed(started: float) -> float:
        return (time.perf_counter() - started) * 1000

    @staticmethod
    def _validate_inputs(*, query: str, top_k: int, min_importance: float, min_relevance: float = 0.0) -> None:
        if not query or not query.strip():
            raise EmptyQueryError("Query cannot be empty")
        if top_k <= 0:
            raise RetrievalValidationError("top_k must be > 0")
        if top_k > 100:
            raise RetrievalValidationError("top_k cannot exceed 100")
        if not 0.0 <= min_importance <= 1.0:
            raise RetrievalValidationError("min_importance must be within [0.0, 1.0]")
        if not 0.0 <= min_relevance <= 1.0:
            raise RetrievalValidationError("min_relevance must be within [0.0, 1.0]")
