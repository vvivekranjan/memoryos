from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import UUID, uuid4

from aimemoryos.agents.context_builder import BuiltContext, ContextBuilder
from aimemoryos.agents.session_manager import AgentSession, SessionManager
from aimemoryos.core.config import config
from aimemoryos.core.exceptions import MemoryNotFoundError
from aimemoryos.core.runtime import MemoryRuntime, build_runtime
from aimemoryos.facts.service import FactResult
from aimemoryos.ingestion.pipeline import IngestionOutcome, IngestionRequest, Pipeline
from aimemoryos.memory.models import (
    BaseMemory,
    LifecycleStateEnum,
    MemoryTypeEnum,
    ProvenanceEnum,
    SpeakerRoleEnum,
    TriggerEnum,
)
from aimemoryos.memory.procedural import ProceduralMemory
from aimemoryos.reasoning.check import CheckResult
from aimemoryos.retrieval.context_assembler import ContextBlock
from aimemoryos.retrieval.engine import RetrievalEngine
from aimemoryos.vector.embedder import Embedder

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestResult:
    """
    ingestion_id       : request-level UUID (also the document_id unless one was given)
    memory_ids         : stored chunk memories
    chunks_created     : chunks produced
    duplicate_detected : the same document was already stored
    """

    ingestion_id: UUID
    memory_ids: list[UUID]
    chunks_created: int
    duplicate_detected: bool
    document_id: str | None = None
    duplicate_of: str | None = None
    fact_ids: list[UUID] = field(default_factory=list)
    hypothesis_ids: list[UUID] = field(default_factory=list)


@dataclass(slots=True)
class RetrieveResult:
    """context: prompt-ready text; raw_result: ranked memories with RetrievalTrace each."""

    context: BuiltContext
    raw_result: Any


class MemoryClient:
    """
    The memoryos SDK for ONE tenant (company or law firm).

    Construction:
      MemoryClient(tenant_id="acme")          # builds the tenant's runtime
      MemoryClient(runtime=runtime)           # use a runtime you built
      MemoryClient(ingestion_pipeline=..., retrieval_engine=..., embedder=...)  # tests

    agent_id records WHICH AI employee wrote a memory. Retrieval searches the
    whole tenant by default (the AI CEO must see what customer care stored);
    pass agent_id to restrict it to one writer.
    """

    def __init__(
        self,
        *,
        tenant_id: str | None = None,
        agent_id: str = "default",
        endpoint: str = "local",
        ingestion_pipeline: Pipeline | None = None,
        retrieval_engine: RetrievalEngine | None = None,
        context_builder: ContextBuilder | None = None,
        session_manager: SessionManager | None = None,
        embedder: Embedder | Any | None = None,
        runtime: MemoryRuntime | None = None,
        **runtime_kwargs: Any,
    ) -> None:
        self.agent_id = agent_id
        self.endpoint = endpoint
        self.context_builder = context_builder or ContextBuilder()
        self.session_manager = session_manager or SessionManager()
        self.runtime = runtime

        if self.runtime is None and (ingestion_pipeline is None or retrieval_engine is None):
            self.runtime = build_runtime(tenant_id=tenant_id, embedder=embedder, **runtime_kwargs)

        if self.runtime is not None:
            self.tenant_id = self.runtime.tenant_id
            self.embedder = embedder or self.runtime.embedder
            self.db_store = self.runtime.duckdb_store
            self.faiss_store = self.runtime.faiss_store
            self.event_log = self.runtime.event_log
            self.graph_store = self.runtime.graph_store
            self.orchestrator = self.runtime.orchestrator
            self.ingestion: Pipeline = ingestion_pipeline or self.runtime.pipeline
            self.retrieval_engine: RetrievalEngine = retrieval_engine or self.runtime.retrieval_engine
        else:
            self.tenant_id = tenant_id or config.default_tenant_id
            self.embedder = embedder or Embedder()
            self.db_store = self.faiss_store = self.event_log = self.graph_store = self.orchestrator = None
            self.ingestion = ingestion_pipeline  # type: ignore[assignment]
            self.retrieval_engine = retrieval_engine  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _require_runtime(self) -> MemoryRuntime:
        if self.runtime is None:
            raise RuntimeError("This operation needs a full runtime (construct MemoryClient with tenant_id or runtime).")
        return self.runtime

    @staticmethod
    def _to_result(request_id: UUID, outcome: IngestionOutcome | dict | None) -> IngestResult:
        if not outcome:
            return IngestResult(ingestion_id=request_id, memory_ids=[], chunks_created=0, duplicate_detected=True)
        if isinstance(outcome, dict):
            if outcome.get("duplicate_detected"):
                return IngestResult(request_id, [], 0, True, outcome.get("document_id"), outcome.get("duplicate_of"))
            ids = outcome.get("memory_ids") or outcome.get("vector_ids") or []
            return IngestResult(
                ingestion_id=request_id,
                memory_ids=[UUID(str(v)) for v in ids],
                chunks_created=outcome.get("total_chunks", len(ids)),
                duplicate_detected=False,
                document_id=outcome.get("document_id"),
                fact_ids=[UUID(str(v)) for v in outcome.get("fact_ids", [])],
                hypothesis_ids=[UUID(str(v)) for v in outcome.get("hypothesis_ids", [])],
            )
        return IngestResult(
            ingestion_id=request_id,
            memory_ids=[UUID(v) for v in outcome.memory_ids],
            chunks_created=outcome.total_chunks,
            duplicate_detected=outcome.duplicate_detected,
            document_id=outcome.document_id,
            duplicate_of=outcome.duplicate_of,
            fact_ids=[UUID(v) for v in outcome.fact_ids],
            hypothesis_ids=[UUID(v) for v in outcome.hypothesis_ids],
        )

    def _request(self, *, content: str, agent_id: str | None, document_id: str | None, request_id: UUID, **kwargs: Any) -> IngestionRequest:
        memory_type = kwargs.pop("memory_type", MemoryTypeEnum.EPISODIC)
        return IngestionRequest(
            document_id=document_id or str(request_id),
            content=content,
            agent_id=agent_id or self.agent_id,
            memory_type=self._coerce_memory_type(memory_type),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------

    async def ingest(
        self,
        *,
        content: str,
        agent_id: Optional[str] = None,
        memory_type: MemoryTypeEnum | str = MemoryTypeEnum.EPISODIC,
        importance_score: float = 0.5,
        session_id: UUID | None = None,
        turn_index: int = 0,
        speaker_role: SpeakerRoleEnum | str = SpeakerRoleEnum.USER,
        referenced_memory_ids: list[UUID] | None = None,
        is_system_message: bool = False,
        tool_call_id: str | None = None,
        ttl_seconds: int = 3600,
        promoted_to: UUID | None = None,
        scratch_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        title: str | None = None,
        source: str | None = None,
        dedupe: bool = True,
        extract_facts: bool = False,
        provenance: ProvenanceEnum | str = ProvenanceEnum.OBSERVED,
    ) -> IngestResult:
        """
        Store text: preprocess -> dedupe -> chunk -> embed -> store.

        memory_type=SEMANTIC (or extract_facts=True) also extracts structured
        facts with the configured LLM. Conversation turns should pass
        dedupe=False so repeated phrases are kept as separate events.
        """
        request_id = uuid4()
        request = self._request(
            content=content,
            agent_id=agent_id,
            document_id=document_id,
            request_id=request_id,
            memory_type=memory_type,
            importance_score=importance_score,
            session_id=session_id,
            turn_index=turn_index,
            speaker_role=speaker_role,
            referenced_memory_ids=referenced_memory_ids,
            is_system_message=is_system_message,
            tool_call_id=tool_call_id,
            ttl_seconds=ttl_seconds,
            promoted_to=promoted_to,
            scratch_data=scratch_data,
            metadata=metadata,
            title=title,
            source=source,
            dedupe=dedupe,
            extract_facts=extract_facts,
            provenance=provenance,
        )
        if hasattr(self.ingestion, "ingest"):
            outcome: Any = await self.ingestion.ingest(request)
        else:  # test doubles implement only ingest_document
            outcome = await self.ingestion.ingest_document(request=request)
        return self._to_result(request_id, outcome)

    async def ingest_file(
        self,
        *,
        path: str | Path,
        agent_id: str | None = None,
        extract_facts: bool = False,
        importance_score: float = 0.6,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        title: str | None = None,
    ) -> IngestResult:
        """Ingest a PDF, Word, PowerPoint, text, Markdown, CSV or JSON file."""
        request_id = uuid4()
        request = self._request(
            content="",
            agent_id=agent_id,
            document_id=document_id,
            request_id=request_id,
            importance_score=importance_score,
            metadata=metadata,
            title=title,
            extract_facts=extract_facts,
        )
        outcome = await self.ingestion.ingest_file(path=path, request=request)
        return self._to_result(request_id, outcome)

    async def ingest_bytes(
        self,
        *,
        data: bytes,
        filename: str,
        agent_id: str | None = None,
        extract_facts: bool = False,
        importance_score: float = 0.6,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        title: str | None = None,
    ) -> IngestResult:
        """Ingest an uploaded file's bytes."""
        request_id = uuid4()
        request = self._request(
            content="",
            agent_id=agent_id,
            document_id=document_id,
            request_id=request_id,
            importance_score=importance_score,
            metadata=metadata,
            title=title,
            extract_facts=extract_facts,
        )
        outcome = await self.ingestion.ingest_bytes(data=data, filename=filename, request=request)
        return self._to_result(request_id, outcome)

    # ------------------------------------------------------------------
    # facts, procedures, hypotheses
    # ------------------------------------------------------------------

    async def add_fact(
        self,
        *,
        entity: str,
        relation: str,
        value: str,
        agent_id: str | None = None,
        value_type: str | None = None,
        unit: str | None = None,
        cardinality: Literal["single", "multi"] | None = None,
        confidence: float = 1.0,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source: str | None = None,
        evidence: str | None = None,
        importance_score: float = 0.7,
        metadata: dict[str, Any] | None = None,
    ) -> FactResult:
        """
        Store one structured fact, e.g. add_fact(entity="Website build",
        relation="price", value="$5,000"). Returns the stored (or existing
        equivalent) fact and any contradictions it created.
        """
        runtime = self._require_runtime()
        return await runtime.facts.add_fact(
            agent_id=agent_id or self.agent_id,
            entity=entity,
            relation=relation,
            value=value,
            value_type=value_type,
            unit=unit,
            cardinality=cardinality,
            confidence=confidence,
            valid_from=valid_from,
            valid_to=valid_to,
            source=source,
            evidence=evidence,
            importance_score=importance_score,
            metadata=metadata,
        )

    def facts(self, *, entity: str | None = None, relation: str | None = None, include_inactive: bool = False) -> list[BaseMemory]:
        from aimemoryos.facts.normalize import normalize_entity, normalize_relation

        runtime = self._require_runtime()
        return runtime.duckdb_store.facts(
            entity_key=normalize_entity(entity) if entity else None,
            relation=normalize_relation(relation) if relation else None,
            active_only=not include_inactive,
        )

    async def add_procedure(
        self,
        *,
        trigger_condition: str,
        steps: list[str],
        agent_id: str | None = None,
        domain: str | None = None,
        importance_score: float = 0.6,
        metadata: dict[str, Any] | None = None,
    ) -> ProceduralMemory:
        """Store how something is done, e.g. the steps of the company's onboarding process."""
        import hashlib

        runtime = self._require_runtime()
        content = f"When: {trigger_condition.strip()}\n" + "\n".join(f"{i}. {s.strip()}" for i, s in enumerate(steps, 1))
        memory = ProceduralMemory(
            agent_id=agent_id or self.agent_id,
            content=content,
            sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            importance_score=importance_score,
            trigger_condition=trigger_condition,
            steps=steps,
            domain=domain,
            metadata=metadata or {},
        )
        embedding = (await self.embedder.generate_embeddings([content]))[0].tolist()
        txn = await runtime.orchestrator.ingest_memory(memory, embedding)
        if not txn.success:
            raise RuntimeError(f"Failed to store procedure: {txn.error}")
        runtime.orchestrator.flush()
        return memory

    async def add_hypothesis(
        self,
        *,
        content: str,
        agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        source_ids: list[UUID] | None = None,
        confidence: float = 0.5,
    ) -> UUID:
        """
        Store an AI conclusion (e.g. the AI CEO's assessment) behind the
        firewall. It is never returned by retrieve() or check() until a human
        approves it with approve_hypothesis().
        """
        import hashlib

        from aimemoryos.memory.episodic import EpisodicMemory

        runtime = self._require_runtime()
        text = content.strip()
        if not text:
            raise ValueError("content cannot be empty")
        memory = EpisodicMemory(
            agent_id=agent_id or self.agent_id,
            content=text,
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            importance_score=max(0.0, min(1.0, confidence)),
            session_id=uuid4(),
            turn_index=0,
            speaker_role=SpeakerRoleEnum.ASSISTANT,
            source_ids=list(source_ids or []),
            provenance=ProvenanceEnum.HYPOTHESISED,
            provenance_confidence=max(0.0, min(1.0, confidence)),
            metadata=metadata or {},
        )
        txn = await runtime.orchestrator.ingest_memory(memory, None)
        if not (txn.success and txn.isolated):
            raise RuntimeError(f"Hypothesis was not stored: {txn.error}")
        return memory.memory_id

    def list_hypotheses(self) -> list[BaseMemory]:
        return self._require_runtime().duckdb_store.list_isolated()

    async def approve_hypothesis(self, *, memory_id: UUID | str, approved_by: str) -> BaseMemory:
        """Human approval: the hypothesis becomes a trusted, searchable memory."""
        runtime = self._require_runtime()
        hypothesis = runtime.duckdb_store.get_isolated(memory_id)
        embedding = (await self.embedder.generate_embeddings([hypothesis.content]))[0].tolist()
        return await runtime.orchestrator.approve_hypothesis(UUID(str(memory_id)), approved_by=approved_by, embedding=embedding)

    def reject_hypothesis(self, *, memory_id: UUID | str, rejected_by: str, reason: str = "") -> None:
        self._require_runtime().orchestrator.reject_hypothesis(UUID(str(memory_id)), rejected_by=rejected_by, reason=reason)

    # ------------------------------------------------------------------
    # contradictions
    # ------------------------------------------------------------------

    def list_contradictions(self, *, resolved: bool | None = False) -> list[dict[str, Any]]:
        return self._require_runtime().duckdb_store.list_contradictions(resolved=resolved)

    def resolve_contradiction(
        self,
        *,
        event_id: str,
        keep: Literal["a", "b", "both"],
        resolved_by: str,
    ) -> dict[str, Any]:
        """
        A human decides which fact is right. The other becomes STALE (kept
        for audit, excluded from search). keep="both" records that both are
        valid (for example they apply to different situations).
        """
        runtime = self._require_runtime()
        store = runtime.duckdb_store
        event = store.get_contradiction(event_id)
        if event is None:
            raise MemoryNotFoundError(f"Contradiction not found: {event_id}")
        if keep not in ("a", "b", "both"):
            raise ValueError("keep must be 'a', 'b' or 'both'")

        if keep != "both":
            winner, loser = (
                (event["memory_id_a"], event["memory_id_b"]) if keep == "a" else (event["memory_id_b"], event["memory_id_a"])
            )
            loser_memory = store.get_memory(loser)
            if getattr(loser_memory.lifecycle_state, "value", loser_memory.lifecycle_state) == LifecycleStateEnum.ACTIVE.value:
                runtime.orchestrator.transition_lifecycle(UUID(loser), LifecycleStateEnum.STALE, TriggerEnum.MANUAL)
            winner_memory = store.get_memory(winner)
            if getattr(winner_memory.lifecycle_state, "value", winner_memory.lifecycle_state) == LifecycleStateEnum.STALE.value:
                runtime.orchestrator.transition_lifecycle(UUID(winner), LifecycleStateEnum.ACTIVE, TriggerEnum.MANUAL)
            store.set_superseded_by(loser, winner)
            resolution = f"kept {winner}; {loser} superseded; by {resolved_by}"
        else:
            resolution = f"both valid; by {resolved_by}"
        store.resolve_contradiction(event_id, resolution)
        return {**event, "resolved": True, "resolution": resolution}

    # ------------------------------------------------------------------
    # retrieval + checking
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        *,
        query: str,
        agent_id: Optional[str] = None,
        top_k: int = 10,
        min_relevance: float = 0.0,
        min_importance: float = 0.0,
        min_score: float | None = None,
        filters: dict[str, Any] | None = None,
        rerank: bool | None = None,
    ) -> RetrieveResult:
        """
        Hybrid search over this tenant's memories.

        min_relevance (0..1) drops weak matches; with a re-ranker, 0.3-0.5 is a
        good "is this really about my question" threshold. min_score is the
        old name for min_relevance and is kept for compatibility.
        """
        if min_score is not None:
            min_relevance = min_score
        embeddings = await self.embedder.generate_embeddings([query])
        query_embedding = embeddings[0].tolist() if len(embeddings) else []

        result = await self.retrieval_engine.retrieve(
            agent_id=agent_id,
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            min_importance=min_importance,
            min_relevance=min_relevance,
            memory_types=self._coerce_memory_types((filters or {}).get("memory_types")),
            rerank=rerank,
        )
        block: ContextBlock = self.retrieval_engine.context_assembler.build_context_block(
            query=query,
            results=result.memories,
            max_memories=self.context_builder.max_memories,
            include_trace=True,
        )
        return RetrieveResult(context=self.context_builder.build(block), raw_result=result)

    async def check(self, requirement: str, *, agent_id: str | None = None, context: str | None = None) -> CheckResult:
        """
        Can we meet this requirement? Returns a verdict (supported,
        partially_supported, contradicted, no_evidence, needs_review) with
        cited supporting and conflicting memories and the gaps.
        """
        return await self._require_runtime().checker.check(requirement, agent_id=agent_id, context=context)

    async def check_many(self, requirements: list[str], *, agent_id: str | None = None, context: str | None = None) -> list[CheckResult]:
        return await self._require_runtime().checker.check_many(requirements, agent_id=agent_id, context=context)

    async def feedback(self, *, memory_id: UUID, score: float, metadata: dict[str, Any] | None = None) -> None:
        """Reserved for relevance feedback; currently a no-op."""
        _ = (memory_id, score, metadata)

    # ------------------------------------------------------------------
    # sessions
    # ------------------------------------------------------------------

    def session(self, *, agent_id: str, metadata: dict[str, Any] | None = None) -> AgentSession:
        return self.session_manager.create_session(agent_id=agent_id, metadata=metadata or {})

    def working_memories(self, *, session_id: UUID):
        return self.session_manager.working_memories(session_id=session_id)

    def advance_turn(self, *, session_id: UUID) -> int:
        return self.session_manager.advance_turn(session_id=session_id)

    def close_session(self, *, session_id: UUID) -> None:
        self.session_manager.close_session(session_id=session_id)

    # ------------------------------------------------------------------
    # maintenance
    # ------------------------------------------------------------------

    async def replay(self, *, agent_id: Optional[str] = None, until: Any, verify_checksums: bool = True, halt_on_gap: bool = True) -> Any:
        raise NotImplementedError("replay() is not implemented yet")

    async def snapshot(self, *, output_path: Path | str, agent_id: Optional[str] = None, since: Any | None = None, verify: bool = True) -> Path:
        """Copy the tenant's event log to output_path (verified unless verify=False)."""
        if self.event_log is None:
            raise RuntimeError("Cannot snapshot: event_log is not initialised in runtime.")
        output = Path(output_path)
        await asyncio.to_thread(self.event_log.snapshot, output_path=output, since=since, verify=verify)
        return output

    async def forget(self, *, memory_id: str | UUID) -> None:
        """Delete a memory (or hypothesis) from every store. Irreversible."""
        if self.orchestrator is None:
            raise RuntimeError("Cannot forget: orchestrator is not initialised in runtime.")
        result = await self.orchestrator.forget_memory(UUID(str(memory_id)))
        if not result.success:
            raise RuntimeError(f"forget() failed: {result.error}")

    async def forget_document(self, *, document_id: str) -> int:
        """Delete a document, its chunks and every fact extracted from it. Returns how many memories were deleted."""
        runtime = self._require_runtime()
        store = runtime.duckdb_store
        ids = store.memory_ids_for_document(document_id)
        ids += [m.memory_id for m in store.list_isolated() if (m.metadata or {}).get("document_id") == document_id]
        for memory_id in ids:
            await self.forget(memory_id=memory_id)
        store.delete_document_record(document_id)
        return len(ids)

    def health(self) -> dict[str, Any]:
        runtime = self._require_runtime()
        status = runtime.orchestrator.healthcheck()
        status["tenant_id"] = runtime.tenant_id
        status["fact_extraction"] = "enabled" if runtime.pipeline.fact_pipeline is not None else "disabled (no LLM key)"
        status["reranker"] = "enabled" if runtime.retrieval_engine.reranker is not None else "disabled"
        return status

    def rebuild_index(self) -> int:
        return self._require_runtime().orchestrator.rebuild_vector_index()

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()

    # ------------------------------------------------------------------
    # coercion
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_memory_type(value: MemoryTypeEnum | str) -> MemoryTypeEnum:
        return value if isinstance(value, MemoryTypeEnum) else MemoryTypeEnum(str(value).upper())

    @staticmethod
    def _coerce_memory_types(values: Any) -> list[MemoryTypeEnum] | None:
        if values is None:
            return None
        if isinstance(values, (str, MemoryTypeEnum)):
            values = [values]
        return [v if isinstance(v, MemoryTypeEnum) else MemoryTypeEnum(str(v).upper()) for v in values]
