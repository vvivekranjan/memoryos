from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aimemoryos.core.config import config
from aimemoryos.facts.extractor import FactExtractor, LLMFactExtractor
from aimemoryos.facts.service import FactService
from aimemoryos.graph.ontology import FalkorDBStore
from aimemoryos.llm.client import LLMClient, default_llm_client
from aimemoryos.reasoning.check import RequirementChecker
from aimemoryos.ingestion.chunker import Chunker
from aimemoryos.ingestion.deduplicator import Deduplicator
from aimemoryos.ingestion.pipeline import FactPipeline, Pipeline
from aimemoryos.ingestion.preprocessor import Preprocessor
from aimemoryos.retrieval.context_assembler import ContextAssembler
from aimemoryos.retrieval.engine import RetrievalEngine
from aimemoryos.retrieval.lexical import LexicalRetriever
from aimemoryos.retrieval.reranker import CrossEncoderReranker, Reranker
from aimemoryos.retrieval.vector_retriever import VectorRetriever
from aimemoryos.storage.duckdb_store import DuckDBStore
from aimemoryos.storage.faiss_store import FAISSStore
from aimemoryos.storage.orchestrator import StorageOrchestrator
from aimemoryos.storage.sqlite_log import SQLiteEventLog
from aimemoryos.vector.embedder import Embedder

logger = logging.getLogger(__name__)

_TENANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_tenant_id(tenant_id: str) -> str:
    """Tenant IDs become folder names, so they are strictly validated."""
    if not isinstance(tenant_id, str) or not _TENANT_ID.fullmatch(tenant_id):
        raise ValueError(
            "tenant_id must be 1-64 characters of letters, digits, '-' or '_' and start with a letter or digit"
        )
    return tenant_id


@dataclass(slots=True, frozen=True)
class RuntimePaths:
    data_dir: Path
    duckdb_path: Path
    faiss_dir: Path
    events_path: Path

    @classmethod
    def for_tenant(cls, tenant_id: str, root: str | Path | None = None) -> "RuntimePaths":
        tenant_dir = Path(root or config.data_dir) / "tenants" / validate_tenant_id(tenant_id)
        paths = cls(
            data_dir=tenant_dir,
            duckdb_path=tenant_dir / "memory.duckdb",
            faiss_dir=tenant_dir / "faiss",
            events_path=tenant_dir / "events.sqlite",
        )
        paths.faiss_dir.mkdir(parents=True, exist_ok=True)
        return paths

    @classmethod
    def from_env(cls) -> "RuntimePaths":
        return cls.for_tenant(config.default_tenant_id)


@dataclass(slots=True)
class MemoryRuntime:
    tenant_id: str
    paths: RuntimePaths
    embedder: Embedder
    chunker: Chunker
    duckdb_store: DuckDBStore
    faiss_store: FAISSStore
    event_log: SQLiteEventLog
    graph_store: FalkorDBStore | None
    orchestrator: StorageOrchestrator
    deduplicator: Deduplicator
    retriever: VectorRetriever
    context_assembler: ContextAssembler
    retrieval_engine: RetrievalEngine
    pipeline: Pipeline
    facts: FactService
    checker: RequirementChecker
    llm: LLMClient | None = None

    def close(self) -> None:
        try:
            self.orchestrator.flush()
        finally:
            self.duckdb_store.close()
            self.event_log.close()


def _connect_graph(tenant_id: str) -> FalkorDBStore | None:
    if not config.graph_enabled:
        return None
    store = FalkorDBStore(
        host=config.falkordb_host,
        port=config.falkordb_port,
        graph_name=f"memoryos_{tenant_id}",
        timeout=2.0,
    )
    store.initialise()
    if not store._initialised:
        logger.warning("runtime | graph store unavailable for tenant %s; continuing without graph", tenant_id)
        return None
    return store


def build_runtime(
    *,
    tenant_id: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    min_chunk_size: int | None = None,
    paths: RuntimePaths | None = None,
    embedder: Embedder | Any | None = None,
    graph_store: FalkorDBStore | None | bool = True,
    allowed_file_root: str | Path | None = None,
    reranker: Reranker | None | str = "auto",
    llm: LLMClient | None | str = "auto",
    fact_extractor: FactExtractor | None | str = "auto",
) -> MemoryRuntime:
    """
    Builds all stores for ONE tenant. Fails loudly if a required store
    (DuckDB, vector index, event log) cannot be opened; the graph is
    optional and its absence is reported by healthcheck().

    llm="auto" uses OpenRouter when OPENROUTER_API_KEY is set, otherwise
    fact extraction and LLM judgement in check() are disabled.
    """
    tenant = validate_tenant_id(tenant_id or config.default_tenant_id)
    runtime_paths = paths or RuntimePaths.for_tenant(tenant)
    runtime_paths.faiss_dir.mkdir(parents=True, exist_ok=True)

    runtime_embedder = embedder or Embedder()
    dimension = int(getattr(runtime_embedder, "embedding_dimension", config.default_dimension))

    chunker = Chunker(
        chunk_size=chunk_size or config.chunk_size,
        overlap=overlap if overlap is not None else config.chunk_overlap,
        min_chunk_size=min_chunk_size or config.min_chunk_size,
    )

    duckdb_store = DuckDBStore(db_path=runtime_paths.duckdb_path)
    duckdb_store.initialise()

    faiss_store = FAISSStore(root_path=runtime_paths.faiss_dir, dimension=dimension)
    faiss_store.load()

    event_log = SQLiteEventLog(db_path=runtime_paths.events_path)

    if graph_store is True:
        graph = _connect_graph(tenant)
    elif graph_store is False:
        graph = None
    else:
        graph = graph_store

    orchestrator = StorageOrchestrator(
        duckdb_store=duckdb_store,
        faiss_store=faiss_store,
        sqlite_log=event_log,
        graph_store=graph,
        embedding_model=str(getattr(runtime_embedder, "model_name", "unknown")),
    )
    # Self-heal: if the vector index is missing or stale, rebuild it from DuckDB.
    orchestrator.reconcile()

    deduplicator = Deduplicator(store=duckdb_store)
    retriever = VectorRetriever(faiss_store=faiss_store, orchestrator=orchestrator, embedder=runtime_embedder)
    context_assembler = ContextAssembler()
    if reranker == "auto":
        reranker = CrossEncoderReranker() if config.rerank_enabled else None
    lexical = LexicalRetriever(duckdb_store.searchable_texts, duckdb_store.write_version)
    retrieval_engine = RetrievalEngine(
        vector_retriever=retriever,
        memory_store=duckdb_store,
        context_assembler=context_assembler,
        graph_store=graph,
        lexical_retriever=lexical,
        reranker=reranker,  # type: ignore[arg-type]
    )
    if llm == "auto":
        llm = default_llm_client()
    if fact_extractor == "auto":
        fact_extractor = LLMFactExtractor(llm) if llm is not None else None  # type: ignore[arg-type]
    facts = FactService(orchestrator=orchestrator, embedder=runtime_embedder, extractor=fact_extractor)  # type: ignore[arg-type]
    checker = RequirementChecker(
        engine=retrieval_engine, embedder=runtime_embedder, duckdb=duckdb_store, llm=llm  # type: ignore[arg-type]
    )
    pipeline = Pipeline(
        orchestrator=orchestrator,
        preprocessor=Preprocessor(),
        deduplicator=deduplicator,
        chunker=chunker,
        embedder=runtime_embedder,
        fact_pipeline=facts if fact_extractor is not None else None,
        allowed_file_root=allowed_file_root,
    )

    runtime = MemoryRuntime(
        tenant_id=tenant,
        paths=runtime_paths,
        embedder=runtime_embedder,
        chunker=chunker,
        duckdb_store=duckdb_store,
        faiss_store=faiss_store,
        event_log=event_log,
        graph_store=graph,
        orchestrator=orchestrator,
        deduplicator=deduplicator,
        retriever=retriever,
        context_assembler=context_assembler,
        retrieval_engine=retrieval_engine,
        pipeline=pipeline,
        facts=facts,
        checker=checker,
        llm=llm,  # type: ignore[arg-type]
    )
    return runtime


class TenantRegistry:
    """
    One runtime per tenant, created on first use. The embedder (the heavy
    model) is shared; every store is separate, so one tenant's data can
    never appear in another tenant's results.
    """

    def __init__(self, *, embedder: Any | None = None, root: str | Path | None = None, **runtime_kwargs: Any):
        self.embedder = embedder or Embedder()
        self.root = root
        # Share one re-ranker model and one LLM client across tenants (both stateless).
        if runtime_kwargs.get("reranker", "auto") == "auto":
            runtime_kwargs["reranker"] = CrossEncoderReranker() if config.rerank_enabled else None
        if runtime_kwargs.get("llm", "auto") == "auto":
            runtime_kwargs["llm"] = default_llm_client()
        self.runtime_kwargs = runtime_kwargs
        self._runtimes: dict[str, MemoryRuntime] = {}
        self._lock = threading.Lock()

    def get(self, tenant_id: str) -> MemoryRuntime:
        tenant = validate_tenant_id(tenant_id)
        with self._lock:
            runtime = self._runtimes.get(tenant)
            if runtime is None:
                runtime = build_runtime(
                    tenant_id=tenant,
                    paths=RuntimePaths.for_tenant(tenant, self.root),
                    embedder=self.embedder,
                    **self.runtime_kwargs,
                )
                self._runtimes[tenant] = runtime
            return runtime

    def tenants(self) -> list[str]:
        with self._lock:
            return sorted(self._runtimes)

    def close(self) -> None:
        with self._lock:
            for runtime in self._runtimes.values():
                runtime.close()
            self._runtimes.clear()
