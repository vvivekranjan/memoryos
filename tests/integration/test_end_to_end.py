"""
End-to-end regression tests over real DuckDB, FAISS and SQLite stores.

A small deterministic embedder (hashed bag of words) replaces the
sentence-transformers model so the tests run offline and fast. Each test
pins a bug that existed before the fix/ceo-ready-memory branch.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aimemoryos.agents.memory_client import MemoryClient
from aimemoryos.core.runtime import RuntimePaths, TenantRegistry, build_runtime
from aimemoryos.facts.extractor import ExtractedFact
from aimemoryos.ingestion.preprocessor import Preprocessor
from aimemoryos.memory.models import ProvenanceEnum
from aimemoryos.reasoning.check import RequirementChecker

DIM = 64


class FakeEmbedder:
    model_name = "fake-bow"
    embedding_dimension = DIM

    async def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype="float32")
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                out[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class FakeExtractor:
    """Returns pre-set facts for any chunk containing their evidence."""

    def __init__(self, facts: list[ExtractedFact]):
        self.facts = facts

    async def extract(self, text: str, *, source: str | None = None) -> list[ExtractedFact]:
        return [f for f in self.facts if f.evidence.lower() in text.lower()]


class FakeLLM:
    def __init__(self, reply: dict[str, Any]):
        self.reply = reply
        self.calls: list[str] = []

    async def complete_json(self, *, system: str, user: str, max_tokens: int = 2000) -> dict[str, Any]:
        self.calls.append(user)
        return self.reply


def make_runtime(root: Path, tenant: str = "acme", **kwargs: Any):
    kwargs.setdefault("graph_store", False)
    kwargs.setdefault("reranker", None)
    kwargs.setdefault("llm", None)
    kwargs.setdefault("fact_extractor", None)
    return build_runtime(
        tenant_id=tenant,
        paths=RuntimePaths.for_tenant(tenant, root),
        embedder=kwargs.pop("embedder", FakeEmbedder()),
        **kwargs,
    )


@pytest.fixture
def root(workspace_tmp_path: Path) -> Path:
    return workspace_tmp_path


def run(coro):
    return asyncio.run(coro)


DOC = (
    "Acme Studio builds marketing websites and booking chatbots for law firms.\n\n"
    "A standard website build costs $5,000 and takes 4 weeks. Our team has 6 developers "
    "who work in Python and TypeScript. We support English and Spanish.\n\n"
    "Invoice INV-2025-000123 4532 0151 1283 0366 was paid on time."
)


def test_vectors_survive_restart(root: Path):
    rt = make_runtime(root)
    client = MemoryClient(runtime=rt)
    run(client.ingest(content=DOC, title="Acme profile"))
    rt.close()

    rt2 = make_runtime(root)
    client2 = MemoryClient(runtime=rt2)
    result = run(client2.retrieve(query="website build price"))
    assert result.raw_result.memories, "index was empty after restart"
    rt2.close()


def test_same_document_is_deduplicated(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    first = run(client.ingest(content=DOC))
    second = run(client.ingest(content=DOC))
    assert not first.duplicate_detected and first.memory_ids
    assert second.duplicate_detected and second.duplicate_of == first.document_id
    client.close()


def test_tenants_are_isolated(root: Path):
    registry = TenantRegistry(embedder=FakeEmbedder(), root=root, graph_store=False, reranker=None, llm=None, fact_extractor=None)
    acme = MemoryClient(runtime=registry.get("acme"))
    globex = MemoryClient(runtime=registry.get("globex"))
    run(acme.ingest(content="Acme charges $5,000 for a website build."))
    # Many more documents in the other tenant must not starve acme's results.
    for i in range(40):
        run(globex.ingest(content=f"Globex note {i}: website build pricing differs by region {i}."))

    acme_hits = run(acme.retrieve(query="website build price")).raw_result.memories
    assert acme_hits and all("Acme" in r.memory.content for r in acme_hits)
    globex_hits = run(globex.retrieve(query="Acme charges")).raw_result.memories
    assert all("Acme" not in r.memory.content for r in globex_hits)
    registry.close()


def test_min_relevance_filters_weak_matches(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    run(client.ingest(content=DOC))
    everything = run(client.retrieve(query="zebra migration patterns", min_relevance=0.0)).raw_result.memories
    strict = run(client.retrieve(query="zebra migration patterns", min_relevance=0.9)).raw_result.memories
    assert len(strict) < len(everything) or not everything
    assert strict == []
    client.close()


def test_keyword_search_finds_exact_identifiers(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    run(client.ingest(content=DOC))
    for i in range(10):
        run(client.ingest(content=f"Unrelated meeting note number {i} about office plants."))
    hits = run(client.retrieve(query="INV-2025-000123", top_k=3)).raw_result.memories
    assert hits and "INV-2025-000123" in hits[0].memory.content
    assert "lexical" in hits[0].trace.retrieved_by
    client.close()


def test_retrieval_context_cites_sources(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    run(client.ingest(content=DOC, title="Acme profile"))
    result = run(client.retrieve(query="website build price"))
    assert "source=Acme profile" in result.context.text
    trace = result.raw_result.memories[0].trace
    assert trace.relevance is not None and 0.0 <= trace.relevance <= 1.0
    client.close()


def test_forget_removes_vector(root: Path):
    rt = make_runtime(root)
    client = MemoryClient(runtime=rt)
    res = run(client.ingest(content="The secret project codename is BLUEHERON."))
    run(client.forget(memory_id=res.memory_ids[0]))
    assert not rt.faiss_store.contains(res.memory_ids[0])
    assert run(client.retrieve(query="BLUEHERON codename")).raw_result.memories == []
    client.close()


def test_forget_document_removes_chunks_and_facts(root: Path):
    extractor = FakeExtractor([
        ExtractedFact(entity="Website build", relation="price", value="$5,000", value_type="money",
                      evidence="A standard website build costs $5,000"),
    ])
    client = MemoryClient(runtime=make_runtime(root, fact_extractor=extractor))
    res = run(client.ingest(content=DOC, extract_facts=True))
    assert res.fact_ids
    deleted = run(client.forget_document(document_id=res.document_id))
    assert deleted == len(res.memory_ids) + len(res.fact_ids)
    assert client.facts(entity="Website build") == []
    client.close()


def test_faiss_clear_really_clears(root: Path):
    rt = make_runtime(root)
    run(MemoryClient(runtime=rt).ingest(content=DOC))
    assert rt.faiss_store.stats()["total_vectors"] > 0
    rt.faiss_store.clear()
    assert rt.faiss_store.stats()["total_vectors"] == 0
    # ...and the index can be rebuilt from DuckDB.
    assert rt.orchestrator.rebuild_vector_index() > 0
    rt.close()


def test_preprocessor_keeps_business_numbers():
    text = "Invoice INV-2025-000123, contract 2025-44-1987, call +1 (415) 555-0100."
    assert Preprocessor(pii_mode="off").clean_sync(text) == text
    redacted = Preprocessor(pii_mode="redact").clean_sync(text + " Card 4532 0151 1283 0366.")
    assert "INV-2025-000123" in redacted and "2025-44-1987" in redacted
    assert "4532 0151 1283 0366" not in redacted


def test_text_that_looks_like_a_filename_is_not_read_from_disk(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    res = run(client.ingest(content="README.md"))
    stored = client.db_store.get_memory(res.memory_ids[0])
    assert stored.content == "README.md"
    client.close()


def test_facts_dedupe_and_contradictions(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    first = run(client.add_fact(entity="Website build", relation="price", value="$5,000"))
    same = run(client.add_fact(entity="website build", relation="Price", value="USD 5000"))
    assert same.duplicate_of == str(first.memory.memory_id)

    conflict = run(client.add_fact(entity="Website build", relation="price", value="$8,000"))
    assert len(conflict.contradictions) == 1
    open_items = client.list_contradictions()
    assert len(open_items) == 1 and open_items[0]["severity"] == pytest.approx(1.0)

    # Multi-valued relations are not conflicts.
    run(client.add_fact(entity="Acme", relation="has_skill", value="Python"))
    skill = run(client.add_fact(entity="Acme", relation="has_skill", value="Java"))
    assert skill.contradictions == []

    # A human resolves: the $8,000 fact is right; $5,000 becomes STALE.
    resolved = client.resolve_contradiction(event_id=open_items[0]["event_id"], keep="a" if open_items[0]["memory_id_a"] == str(conflict.memory.memory_id) else "b", resolved_by="ops@acme")
    assert resolved["resolved"]
    active = client.facts(entity="Website build", relation="price")
    assert [f.object_value for f in active] == ["$8,000"]
    assert client.list_contradictions() == []
    client.close()


def test_semantic_ingest_extracts_grounded_facts(root: Path):
    extractor = FakeExtractor([
        ExtractedFact(entity="Website build", relation="price", value="$5,000", value_type="money",
                      evidence="A standard website build costs $5,000", grounded=True),
        ExtractedFact(entity="Acme", relation="team_size", value="60", value_type="number",
                      evidence="Our team has 6 developers", grounded=False),
    ])
    client = MemoryClient(runtime=make_runtime(root, fact_extractor=extractor))
    res = run(client.ingest(content=DOC, memory_type="SEMANTIC"))
    assert len(res.fact_ids) == 1 and len(res.hypothesis_ids) == 1
    fact = client.facts(entity="Website build")[0]
    assert fact.source_ids and fact.source_ids[0] in res.memory_ids
    # The ungrounded fact waits for a human.
    pending = client.list_hypotheses()
    assert [h.object_value for h in pending] == ["60"]
    client.close()


def test_semantic_ingest_without_extractor_fails_loudly(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    with pytest.raises(Exception, match="Fact extraction is not configured"):
        run(client.ingest(content=DOC, memory_type="SEMANTIC"))
    client.close()


def test_hypothesis_firewall_and_approval(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    hid = run(client.add_hypothesis(content="Globex will probably sign a retainer in Q3."))
    assert run(client.retrieve(query="Globex retainer")).raw_result.memories == []
    promoted = run(client.approve_hypothesis(memory_id=hid, approved_by="ceo@acme"))
    hits = run(client.retrieve(query="Globex retainer")).raw_result.memories
    assert [str(h.memory.memory_id) for h in hits] == [str(promoted.memory_id)]
    assert getattr(promoted.provenance, "value", promoted.provenance) == ProvenanceEnum.RECEIVED_TRUSTED.value
    assert client.list_hypotheses() == []
    client.close()


def test_snapshot_works(root: Path):
    client = MemoryClient(runtime=make_runtime(root))
    run(client.ingest(content=DOC))
    out = run(client.snapshot(output_path=root / "snap.sqlite"))
    assert out.exists() and out.stat().st_size > 0
    client.close()


def test_check_discards_invented_citations(root: Path):
    llm = FakeLLM({
        "verdict": "supported",
        "confidence": 0.9,
        "summary": "Yes.",
        "supporting": [{"label": "E99", "reason": "made up"}],
        "conflicting": [],
        "gaps": [],
    })
    rt = make_runtime(root, llm=llm)
    rt.checker.min_relevance = 0.0
    client = MemoryClient(runtime=rt)
    run(client.ingest(content=DOC))
    result = run(client.check("Can we build a website for $5,000?"))
    assert result.verdict == "needs_review" and result.supporting == []
    client.close()


def test_check_flags_disputed_support(root: Path):
    rt = make_runtime(root)
    client = MemoryClient(runtime=rt)
    run(client.add_fact(entity="Website build", relation="price", value="$5,000"))
    run(client.add_fact(entity="Website build", relation="price", value="$8,000"))
    llm = FakeLLM({
        "verdict": "supported",
        "confidence": 0.9,
        "summary": "Price is covered.",
        "supporting": [{"label": "E1", "reason": "price"}],
        "conflicting": [],
        "gaps": [],
    })
    rt.checker.llm = llm
    rt.checker.min_relevance = 0.0
    result = run(client.check("Website build price $5,000"))
    assert result.open_contradictions
    assert {e.memory_id for e in result.evidence} >= {result.open_contradictions[0]["memory_id_a"], result.open_contradictions[0]["memory_id_b"]}
    assert result.verdict == "needs_review"
    assert "DISPUTED" in llm.calls[0]
    client.close()


def test_check_without_evidence(root: Path):
    rt = make_runtime(root)
    rt.checker.min_relevance = 0.99
    client = MemoryClient(runtime=rt)
    result = run(client.check("Do we have a nuclear engineering licence?"))
    assert result.verdict == "no_evidence"
    client.close()


def test_tenant_id_is_validated(root: Path):
    with pytest.raises(ValueError):
        RuntimePaths.for_tenant("../etc", root)


def test_search_does_not_hang_when_reranker_cannot_load(root: Path, monkeypatch):
    import time

    from aimemoryos.core.config import config
    from aimemoryos.retrieval.reranker import CrossEncoderReranker

    monkeypatch.setattr(config, "rerank_load_wait_seconds", 0.2)
    reranker = CrossEncoderReranker()
    monkeypatch.setattr(reranker, "_load_in_background", lambda: time.sleep(5))
    client = MemoryClient(runtime=make_runtime(root, reranker=reranker))
    run(client.ingest(content=DOC))
    started = time.perf_counter()
    result = run(client.retrieve(query="website build price"))
    assert time.perf_counter() - started < 3
    assert result.raw_result.memories and not result.raw_result.reranked
    client.close()


def test_reranker_scores_set_relevance(root: Path):
    class KeywordReranker:
        async def score(self, query, passages):
            return [0.95 if "$5,000" in p else 0.05 for p in passages]

    client = MemoryClient(runtime=make_runtime(root, reranker=KeywordReranker()))
    run(client.ingest(content=DOC))
    run(client.ingest(content="Our office plants are watered on Fridays."))
    hits = run(client.retrieve(query="website build price", min_relevance=0.5)).raw_result.memories
    assert hits and all("$5,000" in h.memory.content for h in hits)
    assert hits[0].trace.relevance == pytest.approx(0.95)
    client.close()
