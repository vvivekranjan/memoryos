from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from aimemoryos.core.exceptions import IngestionError
from aimemoryos.ingestion.chunker import Chunk, Chunker
from aimemoryos.ingestion.deduplicator import Deduplicator
from aimemoryos.ingestion.multimodal_router import MultimodalRouter
from aimemoryos.ingestion.pdf_loader import PDFLoader
from aimemoryos.ingestion.preprocessor import Preprocessor
from aimemoryos.memory.episodic import EpisodicMemory
from aimemoryos.memory.models import BaseMemory, MemoryTypeEnum, ProvenanceEnum, SpeakerRoleEnum
from aimemoryos.memory.working import WorkingMemory
from aimemoryos.storage.orchestrator import StorageOrchestrator
from aimemoryos.vector.embedder import Embedder

logger = logging.getLogger(__name__)


class FactPipeline(Protocol):
    """Turns stored chunks into structured facts (see aimemoryos.facts)."""

    async def process_chunks(
        self,
        *,
        agent_id: str,
        document_id: str,
        chunks: list[tuple[UUID, str]],
        source: str | None,
    ) -> list[BaseMemory]: ...


@dataclass(slots=True)
class IngestionRequest:
    """Public ingestion request."""

    document_id: str
    content: str
    agent_id: str = "default_agent"
    memory_type: MemoryTypeEnum | str = MemoryTypeEnum.EPISODIC
    importance_score: float = 0.5
    session_id: UUID | str | None = None
    turn_index: int = 0
    speaker_role: SpeakerRoleEnum | str = SpeakerRoleEnum.USER
    referenced_memory_ids: list[UUID | str] | None = None
    is_system_message: bool = False
    tool_call_id: str | None = None
    ttl_seconds: int = 3600
    promoted_to: UUID | str | None = None
    scratch_data: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    provenance: ProvenanceEnum | str = ProvenanceEnum.OBSERVED
    title: str | None = None
    source: str | None = None
    # Documents are deduplicated by content hash. Conversation turns should
    # pass dedupe=False: the same words said twice are two separate events.
    dedupe: bool = True
    extract_facts: bool = False


@dataclass(slots=True)
class IngestionOutcome:
    document_id: str
    memory_ids: list[str] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    total_chunks: int = 0
    total_tokens: int = 0
    duplicate_detected: bool = False
    duplicate_of: str | None = None
    fact_ids: list[str] = field(default_factory=list)
    hypothesis_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["vector_ids"] = data["memory_ids"]  # backwards-compatible key
        return data


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


class Pipeline:
    """
    preprocess -> deduplicate (document) -> chunk -> embed -> persist -> [extract facts]

    A document is stored completely or not at all: if any chunk fails,
    the chunks already written are removed before the error is raised.
    """

    def __init__(
        self,
        *,
        orchestrator: StorageOrchestrator,
        preprocessor: Preprocessor | None = None,
        deduplicator: Deduplicator | None = None,
        chunker: Chunker | None = None,
        embedder: Embedder | None = None,
        fact_pipeline: FactPipeline | None = None,
        allowed_file_root: str | Path | None = None,
    ):
        self.pdf_loader = PDFLoader()
        self.router = MultimodalRouter(self.pdf_loader, allowed_root=allowed_file_root)
        self.preprocessor = preprocessor or Preprocessor()
        self.chunker = chunker or Chunker()
        self.embedder = embedder or Embedder()
        self.orchestrator = orchestrator
        self.deduplicator = deduplicator or Deduplicator(store=orchestrator.duckdb)
        self.fact_pipeline = fact_pipeline

    # ------------------------------------------------------------------

    async def ingest_document(self, *, request: IngestionRequest) -> dict[str, Any]:
        outcome = await self.ingest(request)
        return outcome.as_dict()

    async def ingest_file(self, *, path: str | Path, request: IngestionRequest) -> IngestionOutcome:
        text = await self.router.extract_file(path)
        request.content = text
        request.source = request.source or str(path)
        request.title = request.title or Path(path).name
        return await self.ingest(request)

    async def ingest_bytes(self, *, data: bytes, filename: str, request: IngestionRequest) -> IngestionOutcome:
        text = await self.router.extract_bytes(data, filename)
        request.content = text
        request.source = request.source or filename
        request.title = request.title or filename
        return await self.ingest(request)

    async def ingest(self, request: IngestionRequest) -> IngestionOutcome:
        memory_type = _coerce_memory_type(request.memory_type)
        if memory_type == MemoryTypeEnum.PROCEDURAL:
            raise IngestionError("Use MemoryClient.add_procedure() to store procedures (trigger + steps).")
        wants_facts = request.extract_facts or memory_type == MemoryTypeEnum.SEMANTIC
        if wants_facts and self.fact_pipeline is None:
            raise IngestionError(
                "Fact extraction is not configured. Set OPENROUTER_API_KEY (or pass a fact extractor) "
                "or use MemoryClient.add_fact() to store a fact directly."
            )
        if memory_type == MemoryTypeEnum.SEMANTIC:
            # Source text is stored as observed passages; facts are extracted from it.
            memory_type = MemoryTypeEnum.EPISODIC

        clean_text = await self.preprocessor.clean(request.content)
        doc_hash = Deduplicator.compute_hash(clean_text)

        if request.dedupe:
            existing = await asyncio.to_thread(self.orchestrator.duckdb.document_by_sha, doc_hash)
            if existing is not None or await self.deduplicator.is_duplicate(
                agent_id=request.agent_id, content_hash=doc_hash
            ):
                return IngestionOutcome(
                    document_id=request.document_id,
                    duplicate_detected=True,
                    duplicate_of=existing["document_id"] if existing else None,
                )

        chunking = self.chunker.chunk(clean_text)
        texts = [c.content for c in chunking.chunks]
        embeddings = await self.embedder.generate_embeddings(texts)
        if len(embeddings) != len(chunking.chunks):
            raise IngestionError("Mismatch between embeddings and chunks length.")

        written: list[BaseMemory] = []
        try:
            for chunk, embedding in zip(chunking.chunks, embeddings):
                memory = self._build_memory(request=request, chunk=chunk, memory_type=memory_type)
                txn = await self.orchestrator.ingest_memory(memory, embedding.tolist())
                if not txn.success:
                    raise IngestionError(f"Failed to store chunk {chunk.chunk_index}: {txn.error}")
                if not txn.isolated:
                    written.append(memory)
        except Exception:
            for memory in written:
                await self.orchestrator.forget_memory(memory.memory_id)
            self.orchestrator.flush()
            raise

        if request.dedupe:
            await asyncio.to_thread(
                self.orchestrator.duckdb.insert_document,
                document_id=request.document_id,
                agent_id=request.agent_id,
                sha256=doc_hash,
                chunk_count=len(written),
                title=request.title,
                source=request.source,
                metadata=request.metadata or {},
            )
        self.orchestrator.flush()

        outcome = IngestionOutcome(
            document_id=request.document_id,
            memory_ids=[str(m.memory_id) for m in written],
            chunks=[asdict(c) for c in chunking.chunks],
            total_chunks=chunking.total_chunks,
            total_tokens=chunking.total_tokens,
        )

        if wants_facts and written:
            facts = await self.fact_pipeline.process_chunks(  # type: ignore[union-attr]
                agent_id=request.agent_id,
                document_id=request.document_id,
                chunks=[(m.memory_id, m.content) for m in written],
                source=request.source or request.title,
            )
            for fact in facts:
                bucket = outcome.hypothesis_ids if _is_isolated(fact) else outcome.fact_ids
                bucket.append(str(fact.memory_id))

        return outcome

    # ------------------------------------------------------------------

    @staticmethod
    def _build_memory(*, request: IngestionRequest, chunk: Chunk, memory_type: MemoryTypeEnum) -> BaseMemory:
        metadata = {
            **(request.metadata or {}),
            "document_id": request.document_id,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "token_count": chunk.token_count,
        }
        if request.title:
            metadata.setdefault("title", request.title)
        if request.source:
            metadata.setdefault("source", request.source)

        common = dict(
            memory_id=uuid4(),
            agent_id=request.agent_id,
            content=chunk.content,
            sha256=_content_sha256(chunk.content),
            importance_score=request.importance_score,
            session_id=_coerce_uuid(request.session_id) if request.session_id else uuid4(),
            metadata=metadata,
            provenance=request.provenance,
        )

        if memory_type == MemoryTypeEnum.WORKING:
            return WorkingMemory(
                **common,
                ttl_seconds=request.ttl_seconds,
                promoted_to=_coerce_uuid(request.promoted_to) if request.promoted_to else None,
                scratch_data=request.scratch_data or {},
            )
        return EpisodicMemory(
            **common,
            turn_index=request.turn_index,
            speaker_role=_coerce_speaker_role(request.speaker_role),
            is_system_message=request.is_system_message,
            referenced_memory_ids=[_coerce_uuid(m) for m in (request.referenced_memory_ids or [])],
            tool_call_id=request.tool_call_id,
        )


def _is_isolated(memory: BaseMemory) -> bool:
    prov = getattr(memory.provenance, "value", memory.provenance)
    return prov in (ProvenanceEnum.HYPOTHESISED.value, ProvenanceEnum.IMAGINED.value)


def _coerce_uuid(value: UUID | str) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


def _coerce_memory_type(value: MemoryTypeEnum | str) -> MemoryTypeEnum:
    return value if isinstance(value, MemoryTypeEnum) else MemoryTypeEnum(str(value).upper())


def _coerce_speaker_role(value: SpeakerRoleEnum | str) -> SpeakerRoleEnum:
    return value if isinstance(value, SpeakerRoleEnum) else SpeakerRoleEnum(str(value).upper())
