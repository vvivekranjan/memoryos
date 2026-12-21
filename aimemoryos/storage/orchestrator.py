from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Protocol
from uuid import UUID, uuid4

from aimemoryos.core.exceptions import MemoryNotFoundError
from aimemoryos.graph.ontology import FalkorDBStore
from aimemoryos.memory.models import (
    BaseEvent,
    BaseMemory,
    EventTypeEnum,
    IngestionPayload,
    LifecycleStateEnum,
    LifecycleTransitionPayload,
    MemoryTypeEnum,
    ProvenanceEnum,
    RetrievalPayload,
    TriggerEnum,
)
from aimemoryos.storage.duckdb_store import DuckDBStore, enum_value
from aimemoryos.storage.faiss_store import FAISSStore
from aimemoryos.storage.hallucination_firewall import HallucinationFirewall
from aimemoryos.storage.sqlite_log import SQLiteEventLog

logger = logging.getLogger(__name__)


class EventLog(Protocol):
    def log_ingestion(self, *, agent_id: str, payload: IngestionPayload) -> BaseEvent: ...
    def log_retrieval(self, *, agent_id: str, payload: RetrievalPayload) -> BaseEvent: ...
    def log_lifecycle_transition(self, *, agent_id: str, payload: LifecycleTransitionPayload) -> BaseEvent: ...


@dataclass(slots=True)
class TransactionResult:
    success: bool
    txn_id: Optional[str] = None
    rollback_performed: bool = False
    error: Optional[str] = None
    isolated: bool = False


class StorageOrchestrator:
    """
    Single write coordinator for all cross-store operations of one tenant.

    WRITE ORDER: SQLite event log -> DuckDB (memory + embedding, one
    transaction) -> FAISS -> FalkorDB (best effort).

    If a later step fails, earlier DuckDB writes are compensated (deleted) so
    the stores never disagree about which memories exist. The SQLite log is
    append-only and records the attempt either way.

    FAISS changes are held in memory until flush(); callers flush once per
    batch (the pipeline flushes once per document).
    """

    def __init__(
        self,
        *,
        duckdb_store: DuckDBStore,
        faiss_store: FAISSStore,
        sqlite_log: SQLiteEventLog | EventLog,
        graph_store: Optional[FalkorDBStore] = None,
        embedding_model: str = "unknown",
    ) -> None:
        self.duckdb = duckdb_store
        self.faiss = faiss_store
        self.event_log = sqlite_log
        self.graph = graph_store
        self.embedding_model = embedding_model
        self.firewall = HallucinationFirewall(self.duckdb)

    # ------------------------------------------------------------------
    # guards
    # ------------------------------------------------------------------

    @staticmethod
    def _should_index(memory: BaseMemory) -> bool:
        """Unpromoted WorkingMemory is session scratch and never searchable."""
        if enum_value(memory.memory_type) == MemoryTypeEnum.WORKING.value:
            return getattr(memory, "promoted_to", None) is not None
        return True

    # Backwards-compatible name
    _should_index_in_faiss = _should_index

    @staticmethod
    def _enforce_working_memory_expiry(memory: BaseMemory) -> None:
        if enum_value(memory.memory_type) != MemoryTypeEnum.WORKING.value:
            return
        ttl = getattr(memory, "ttl_seconds", None)
        expires_at = getattr(memory, "expires_at", None)
        if ttl is None or expires_at is None:
            return
        expected = memory.created_at + timedelta(seconds=ttl)
        if abs((expires_at - expected).total_seconds()) > 1.0:
            raise ValueError(
                f"WorkingMemory expires_at={expires_at!r} must equal created_at + ttl_seconds ({expected!r})"
            )

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------

    async def ingest_memory(
        self,
        memory: BaseMemory,
        embedding: list[float] | None,
    ) -> TransactionResult:
        # 1. Firewall: hypotheses never enter the fact store.
        if self.firewall.enforce_ingestion_routing(memory):
            logger.info("orchestrator | memory %s routed to isolated store", memory.memory_id)
            return TransactionResult(success=True, error="Routed to isolated store", isolated=True)

        # 2. Working memory expiry invariant.
        try:
            self._enforce_working_memory_expiry(memory)
        except ValueError as exc:
            return TransactionResult(success=False, error=str(exc))

        index_it = self._should_index(memory)
        if index_it and embedding is None:
            return TransactionResult(success=False, error="An embedding is required for searchable memories")

        # 3. Event log first: if it fails nothing else is written.
        try:
            self.event_log.log_ingestion(
                agent_id=memory.agent_id,
                payload=IngestionPayload(
                    memory_id=memory.memory_id,
                    memory_type=enum_value(memory.memory_type),
                    sha256=memory.sha256,
                    chunks_created=1,
                    modality=enum_value(memory.modality),
                    pipeline_stages_ms={},
                    entity_count=0,
                    relation_count=0,
                    provenance=str(enum_value(memory.provenance)),
                ),
            )
        except Exception as exc:
            logger.error("orchestrator | event log write failed, aborting | memory_id=%s | %s", memory.memory_id, exc)
            return TransactionResult(success=False, error=f"SQLite write failed: {exc}")

        # 4. DuckDB: memory + embedding atomically.
        try:
            self.duckdb.insert_memory(
                memory,
                embedding=list(embedding) if (index_it and embedding is not None) else None,
                embedding_model=self.embedding_model,
            )
        except Exception as exc:
            logger.exception("orchestrator | DuckDB write failed | memory_id=%s", memory.memory_id)
            return TransactionResult(success=False, error=f"DuckDB write failed: {exc}")

        # 5. FAISS. On failure, compensate so DuckDB never holds an unsearchable memory.
        if index_it:
            try:
                self.faiss.add_embedding(
                    embedding=embedding,
                    memory_id=memory.memory_id,
                    agent_id=memory.agent_id,
                    memory_type=enum_value(memory.memory_type),
                    lifecycle_state=enum_value(memory.lifecycle_state),
                )
            except Exception as exc:
                logger.error("orchestrator | FAISS write failed, rolling back | memory_id=%s | %s", memory.memory_id, exc)
                try:
                    self.duckdb.delete_memory(memory.memory_id)
                    rolled_back = True
                except Exception:
                    logger.exception("orchestrator | compensation failed | memory_id=%s", memory.memory_id)
                    rolled_back = False
                return TransactionResult(success=False, rollback_performed=rolled_back, error=f"FAISS write failed: {exc}")

        # 6. Graph: best effort.
        if self.graph is not None:
            await self._graph_write_memory(memory)
            await self._graph_write_edges(memory)

        return TransactionResult(success=True)

    def flush(self) -> None:
        """Persist pending vector-index changes to disk."""
        self.faiss.persist_if_dirty()

    async def _graph_write_memory(self, memory: BaseMemory) -> None:
        try:
            await self.graph.save_memory(memory)
        except Exception as exc:
            logger.warning("orchestrator | graph node write failed (best effort) | memory_id=%s | %s", memory.memory_id, exc)

    async def _graph_write_edges(self, memory: BaseMemory) -> None:
        related: list[UUID] = []
        for field_name in ("source_ids", "referenced_memory_ids"):
            related.extend(getattr(memory, field_name, None) or [])
        for related_id in related:
            try:
                await self.graph.save_edge(
                    from_id=str(memory.memory_id),
                    to_id=str(related_id),
                    relation="REFERENCES",
                    rel_table="RELATES",
                )
            except Exception as exc:
                logger.warning("orchestrator | graph edge write failed | %s -> %s | %s", memory.memory_id, related_id, exc)

    # ------------------------------------------------------------------
    # reads
    # ------------------------------------------------------------------

    def retrieve_memory(self, memory_id: UUID) -> BaseMemory:
        memory = self.duckdb.get_memory(memory_id)
        self.duckdb.update_access_metadata(memory_id)
        try:
            self.event_log.log_retrieval(
                agent_id=memory.agent_id,
                payload=RetrievalPayload(
                    memory_id=memory.memory_id,
                    importance_before=memory.importance_score,
                    importance_after=memory.importance_score,
                    access_count_after=memory.access_count + 1,
                    retrieval_score=1.0,
                ),
            )
        except Exception as exc:
            logger.warning("orchestrator | retrieval event log failed (non-fatal) | %s | %s", memory_id, exc)
        return self.duckdb.get_memory(memory_id)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def transition_lifecycle(
        self,
        memory_id: UUID,
        new_state: LifecycleStateEnum,
        trigger: TriggerEnum = TriggerEnum.MANUAL,
    ) -> None:
        memory = self.duckdb.get_memory(memory_id)
        old_state = memory.lifecycle_state
        if enum_value(old_state) == LifecycleStateEnum.PRUNED.value:
            raise ValueError(f"PRUNED is terminal; transition to {new_state!r} rejected for {memory_id}")

        self.event_log.log_lifecycle_transition(
            agent_id=memory.agent_id,
            payload=LifecycleTransitionPayload(
                memory_id=memory.memory_id,
                old_state=old_state,
                new_state=new_state,
                trigger=trigger,
                importance_at_transition=memory.importance_score,
            ),
        )
        self.duckdb.apply_lifecycle_transition(memory_id, new_state)
        if self.faiss.contains(memory_id):
            self.faiss.update_lifecycle_state(memory_id=memory_id, new_state=new_state)
            self.flush()

    # ------------------------------------------------------------------
    # forget
    # ------------------------------------------------------------------

    async def forget_memory(self, memory_id: UUID) -> TransactionResult:
        """Deletes a memory (or hypothesis) from every store."""
        try:
            memory = self.duckdb.get_memory(memory_id)
        except MemoryNotFoundError:
            try:
                memory = self.duckdb.get_isolated(memory_id)
            except MemoryNotFoundError:
                return TransactionResult(success=False, error=f"Memory {memory_id} not found")

        try:
            self.event_log.append_event(
                event_type=EventTypeEnum.MEMORY_PRUNED,
                agent_id=memory.agent_id,
                payload={"memory_id": str(memory_id)},
            )
        except Exception as exc:
            return TransactionResult(success=False, error=f"SQLite event log failure: {exc}")

        # Vector first: if this fails the memory is still fully present (consistent).
        try:
            self.faiss.remove_embedding(memory_id=memory_id)
        except Exception as exc:
            return TransactionResult(success=False, error=f"FAISS deletion failed: {exc}")

        try:
            self.duckdb.delete_memory(memory_id)
        except Exception as exc:
            logger.error("orchestrator | DuckDB deletion failed after FAISS removal | %s | %s", memory_id, exc)
            return TransactionResult(success=False, error=f"DuckDB deletion failed: {exc}")

        self.flush()

        if self.graph is not None:
            try:
                await self.graph.delete_memory(str(memory_id))
            except Exception as exc:
                logger.warning("orchestrator | graph deletion failed | %s | %s", memory_id, exc)

        return TransactionResult(success=True)

    # ------------------------------------------------------------------
    # hypotheses (human approval)
    # ------------------------------------------------------------------

    async def approve_hypothesis(
        self,
        memory_id: UUID,
        *,
        approved_by: str,
        embedding: list[float],
    ) -> BaseMemory:
        """Promote an isolated hypothesis into the fact store after human approval."""
        hypothesis = self.duckdb.get_isolated(memory_id)
        data = hypothesis.model_dump()
        data["memory_id"] = uuid4()
        data["provenance"] = ProvenanceEnum.RECEIVED_TRUSTED
        data["provenance_confidence"] = 1.0
        data["source_ids"] = [*hypothesis.source_ids, hypothesis.memory_id]
        data["metadata"] = {
            **(hypothesis.metadata or {}),
            "approved_by": approved_by,
            "approved_at": datetime.now(timezone.utc).isoformat(),
            "promoted_from_hypothesis": str(hypothesis.memory_id),
        }
        if "promoted_from" in type(hypothesis).model_fields:
            data["promoted_from"] = hypothesis.memory_id
        promoted = type(hypothesis).model_validate(data)

        result = await self.ingest_memory(promoted, embedding)
        if not result.success:
            raise RuntimeError(f"Approval failed: {result.error}")
        self.duckdb.delete_isolated(memory_id)
        self.flush()
        return promoted

    def reject_hypothesis(self, memory_id: UUID, *, rejected_by: str, reason: str = "") -> None:
        hypothesis = self.duckdb.get_isolated(memory_id)
        self.event_log.append_event(
            event_type=EventTypeEnum.MEMORY_PRUNED,
            agent_id=hypothesis.agent_id,
            payload={"memory_id": str(memory_id), "rejected_by": rejected_by, "reason": reason},
        )
        self.duckdb.delete_isolated(memory_id)

    # ------------------------------------------------------------------
    # vector index maintenance
    # ------------------------------------------------------------------

    def rebuild_vector_index(self) -> int:
        """Rebuild FAISS exactly from the embeddings stored in DuckDB."""
        count = self.faiss.rebuild(self.duckdb.iter_embeddings())
        logger.info("orchestrator | vector index rebuilt with %d vectors", count)
        return count

    def reconcile(self) -> dict[str, Any]:
        """Make sure every stored embedding is in the index and nothing else is. Rebuilds on mismatch."""
        stored = {str(mid) for mid, _, _ in self.duckdb.iter_embeddings()}
        indexed = self.faiss.ids()
        if stored == indexed:
            return {"rebuilt": False, "vectors": len(indexed)}
        logger.warning(
            "orchestrator | vector index out of sync (db=%d index=%d), rebuilding", len(stored), len(indexed)
        )
        return {"rebuilt": True, "vectors": self.rebuild_vector_index()}

    # ------------------------------------------------------------------
    # health
    # ------------------------------------------------------------------

    def healthcheck(self) -> dict[str, Any]:
        status: dict[str, Any] = {}
        try:
            status["duckdb"] = "healthy" if self.duckdb.ping() else "unhealthy"
        except Exception as exc:
            status["duckdb"] = f"unhealthy: {exc}"
        try:
            counts = self.duckdb.counts()
            stats = self.faiss.stats()
            in_sync = counts["embeddings"] == stats["total_vectors"]
            status["faiss"] = "healthy" if in_sync else "out_of_sync"
            status["counts"] = {**counts, "vectors": stats["total_vectors"]}
        except Exception as exc:
            status["faiss"] = f"unhealthy: {exc}"
        try:
            self.event_log.conn.execute("SELECT 1")
            status["event_log"] = "healthy"
        except Exception as exc:
            status["event_log"] = f"unhealthy: {exc}"
        if self.graph is None:
            status["graph"] = "not_configured"
        else:
            status["graph"] = "healthy" if getattr(self.graph, "_initialised", False) else "unavailable"
        core = ("duckdb", "faiss", "event_log")
        status["status"] = "healthy" if all(status.get(k) == "healthy" for k in core) else "unhealthy"
        return status
