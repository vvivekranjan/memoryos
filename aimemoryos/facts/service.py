from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from aimemoryos.facts.extractor import ExtractedFact, FactExtractor
from aimemoryos.facts.normalize import normalize_entity, normalize_relation, parse_value, values_equivalent
from aimemoryos.graph.contradiction_detector import (
    MULTI_VALUED_RELATIONS,
    ContradictionResult,
    detect_and_flag,
)
from aimemoryos.memory.models import BaseMemory, ProvenanceEnum
from aimemoryos.memory.semantic import SemanticMemory
from aimemoryos.storage.orchestrator import StorageOrchestrator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FactResult:
    memory: BaseMemory
    contradictions: list[ContradictionResult] = field(default_factory=list)
    duplicate_of: str | None = None
    isolated: bool = False  # stored as a hypothesis awaiting human approval


def fact_sentence(entity: str, relation: str, value: str, valid_from: str | None = None, valid_to: str | None = None) -> str:
    text = f"{entity} - {relation.replace('_', ' ')}: {value}"
    if valid_from and valid_to:
        text += f" (from {valid_from} to {valid_to})"
    elif valid_from:
        text += f" (from {valid_from})"
    elif valid_to:
        text += f" (until {valid_to})"
    return text


class FactService:
    """
    Stores structured facts for one tenant.

    - Equivalent facts are stored once ("$5,000" and "USD 5000" for the same
      price are the same fact).
    - Facts whose value could not be verified in their source become
      hypotheses (firewall) and wait for human approval.
    - Every new fact is checked against existing facts; contradictions are
      recorded for the AI CEO and a human to resolve.
    """

    def __init__(
        self,
        *,
        orchestrator: StorageOrchestrator,
        embedder: Any,
        extractor: FactExtractor | None = None,
        concurrency: int = 4,
    ):
        self.orchestrator = orchestrator
        self.duckdb = orchestrator.duckdb
        self.embedder = embedder
        self.extractor = extractor
        self._semaphore = asyncio.Semaphore(concurrency)
        # Serialise fact writes so two concurrent equal facts cannot both be stored.
        self._write_lock = asyncio.Lock()

    async def add_fact(
        self,
        *,
        agent_id: str,
        entity: str,
        relation: str,
        value: str,
        value_type: str | None = None,
        unit: str | None = None,
        cardinality: str | None = None,
        confidence: float = 1.0,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source: str | None = None,
        evidence: str | None = None,
        source_ids: list[UUID] | None = None,
        provenance: ProvenanceEnum | str = ProvenanceEnum.OBSERVED,
        importance_score: float = 0.7,
        entity_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        flush: bool = True,
    ) -> FactResult:
        entity = entity.strip()
        relation = normalize_relation(relation)
        if not entity or not relation or not str(value).strip():
            raise ValueError("entity, relation and value are required")

        entity_key = normalize_entity(entity)
        parsed = parse_value(str(value), value_type)
        if cardinality not in ("single", "multi"):
            cardinality = "multi" if relation in MULTI_VALUED_RELATIONS else "single"

        meta = {
            **(metadata or {}),
            "entity_key": entity_key,
            "value_type": parsed.kind,
            "numeric_value": parsed.number,
            "unit": unit or parsed.unit,
            "canonical_value": parsed.canonical,
            "cardinality": cardinality,
            "valid_from": valid_from,
            "valid_to": valid_to,
        }
        if evidence:
            meta["evidence"] = evidence
        if source:
            meta.setdefault("title", source)
            meta.setdefault("source", source)

        content = fact_sentence(entity, relation, str(value).strip(), valid_from, valid_to)
        if evidence:
            content += f'. Source text: "{evidence}"'

        async with self._write_lock:
            existing = await asyncio.to_thread(self.duckdb.facts, entity_key=entity_key, relation=relation)
            prov = getattr(provenance, "value", provenance)
            if prov not in (ProvenanceEnum.HYPOTHESISED.value, ProvenanceEnum.IMAGINED.value):
                for other in existing:
                    other_meta = other.metadata or {}
                    same_period = (other_meta.get("valid_from"), other_meta.get("valid_to")) == (valid_from, valid_to)
                    if same_period and values_equivalent(
                        parse_value(other.object_value, other_meta.get("value_type")), parsed
                    ):
                        return FactResult(memory=other, duplicate_of=str(other.memory_id))

            memory = SemanticMemory(
                memory_id=uuid4(),
                agent_id=agent_id,
                content=content,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                importance_score=importance_score,
                entity=entity,
                relation=relation,
                object_value=str(value).strip(),
                confidence=max(0.0, min(1.0, float(confidence))),
                entity_type=entity_type,
                source_url=source,
                source_ids=list(source_ids or []),
                provenance=provenance,
                provenance_confidence=max(0.0, min(1.0, float(confidence))),
                metadata=meta,
            )
            embedding = (await self.embedder.generate_embeddings([content]))[0].tolist()
            txn = await self.orchestrator.ingest_memory(memory, embedding)
            if not txn.success:
                raise RuntimeError(f"Failed to store fact: {txn.error}")
            if txn.isolated:
                return FactResult(memory=memory, isolated=True)

            contradictions = await detect_and_flag(
                memory, existing, graph_store=self.orchestrator.graph, duckdb_store=self.duckdb
            )
            if flush:
                self.orchestrator.flush()
            return FactResult(memory=memory, contradictions=contradictions)

    async def store_extracted(
        self,
        fact: ExtractedFact,
        *,
        agent_id: str,
        source: str | None,
        source_ids: list[UUID],
        document_id: str | None,
        flush: bool = False,
    ) -> FactResult:
        return await self.add_fact(
            agent_id=agent_id,
            entity=fact.entity,
            relation=fact.relation,
            value=fact.value,
            value_type=fact.value_type,
            unit=fact.unit,
            cardinality=fact.cardinality,
            confidence=fact.confidence,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
            source=source,
            evidence=fact.evidence,
            source_ids=source_ids,
            entity_type=fact.entity_type,
            # A value not found in its own quote is not trusted: hold it for review.
            provenance=ProvenanceEnum.OBSERVED if fact.grounded else ProvenanceEnum.HYPOTHESISED,
            metadata={"document_id": document_id, "extracted": True} if document_id else {"extracted": True},
            flush=flush,
        )

    async def process_chunks(
        self,
        *,
        agent_id: str,
        document_id: str,
        chunks: list[tuple[UUID, str]],
        source: str | None,
    ) -> list[BaseMemory]:
        """FactPipeline implementation: extract, verify and store facts from document chunks."""
        if self.extractor is None:
            return []

        async def _extract(chunk_text: str) -> list[ExtractedFact]:
            async with self._semaphore:
                try:
                    return await self.extractor.extract(chunk_text, source=source)  # type: ignore[union-attr]
                except Exception:
                    logger.exception("facts | extraction failed for a chunk of %s", document_id)
                    return []

        extracted = await asyncio.gather(*(_extract(text) for _, text in chunks))
        stored: list[BaseMemory] = []
        for (chunk_id, _), facts in zip(chunks, extracted):
            for fact in facts:
                try:
                    result = await self.store_extracted(
                        fact, agent_id=agent_id, source=source, source_ids=[chunk_id], document_id=document_id
                    )
                except Exception:
                    logger.exception("facts | failed to store fact %s/%s", fact.entity, fact.relation)
                    continue
                if result.duplicate_of is None:
                    stored.append(result.memory)
        self.orchestrator.flush()
        return stored
