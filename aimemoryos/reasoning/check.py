"""
Requirement checking for the AI CEO.

check("Build a booking chatbot in Spanish within 6 weeks for under $25k")
returns supporting evidence, conflicting evidence and gaps, each with
citations to stored memories. The judgement is grounded: the model only
sees retrieved evidence, may only cite evidence it was shown, and any
citation it invents is discarded.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from aimemoryos.core.config import config
from aimemoryos.llm.client import LLMClient
from aimemoryos.retrieval.context_assembler import describe_source
from aimemoryos.retrieval.engine import RetrievalEngine

logger = logging.getLogger(__name__)

VERDICTS = ("supported", "partially_supported", "contradicted", "no_evidence", "needs_review")

JUDGE_PROMPT = """You check evidence for an AI executive that decides whether a company can take on client work.
Judge the requirement ONLY against the numbered evidence. Do not use outside knowledge. Do not assume capabilities that are not stated.

Verdicts:
- "supported": the evidence shows the company can fully meet the requirement.
- "partially_supported": some parts are covered by evidence, others are missing or uncertain.
- "contradicted": the evidence shows the requirement cannot be met as stated (price, capacity, timeline, skill or policy conflict), or the evidence disagrees with itself on a point the requirement depends on.
- "no_evidence": nothing in the evidence is relevant.

Rules:
- Cite evidence only by its label (E1, E2, ...).
- Evidence marked DISPUTED is contested by other stored facts: do not treat it as settled; mention the dispute.
- List every part of the requirement that no evidence covers in "gaps".
- "confidence" (0 to 1) is how sure you are of the verdict given the evidence.

Return JSON:
{"verdict": "...", "confidence": 0.0, "summary": "one or two sentences",
 "supporting": [{"label": "E1", "reason": "..."}],
 "conflicting": [{"label": "E2", "reason": "..."}],
 "gaps": ["..."]}"""


@dataclass(slots=True)
class Evidence:
    label: str
    memory_id: str
    content: str
    source: str | None
    relevance: float | None
    memory_type: str
    provenance: str
    disputed_by: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Finding:
    memory_id: str
    label: str
    reason: str
    source: str | None = None


@dataclass(slots=True)
class CheckResult:
    requirement: str
    verdict: str
    confidence: float
    summary: str
    supporting: list[Finding]
    conflicting: list[Finding]
    gaps: list[str]
    open_contradictions: list[dict[str, Any]]
    evidence: list[Evidence]
    judged_by: str  # "llm" or "retrieval"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _value(x: Any) -> str:
    return str(getattr(x, "value", x))


class RequirementChecker:
    def __init__(
        self,
        *,
        engine: RetrievalEngine,
        embedder: Any,
        duckdb: Any,
        llm: LLMClient | None = None,
        min_relevance: float | None = None,
        top_k: int = 8,
    ):
        self.engine = engine
        self.embedder = embedder
        self.duckdb = duckdb
        self.llm = llm
        self.min_relevance = config.evidence_min_relevance if min_relevance is None else min_relevance
        self.top_k = top_k

    async def gather_evidence(self, requirement: str, *, agent_id: str | None = None) -> tuple[list[Evidence], list[dict[str, Any]]]:
        embedding = (await self.embedder.generate_embeddings([requirement]))[0].tolist()
        result = await self.engine.retrieve(
            query=requirement,
            query_embedding=embedding,
            agent_id=agent_id,
            top_k=self.top_k,
            min_relevance=self.min_relevance,
        )
        memories = [(r.memory, r.trace.relevance if r.trace else None) for r in result.memories]
        ids = {str(m.memory_id) for m, _ in memories}

        open_conflicts = [
            c
            for c in await asyncio.to_thread(self.duckdb.list_contradictions, resolved=False)
            if c["memory_id_a"] in ids or c["memory_id_b"] in ids
        ]
        # Show both sides of every dispute, even if retrieval found only one.
        for conflict in open_conflicts:
            for mid in (conflict["memory_id_a"], conflict["memory_id_b"]):
                if mid not in ids:
                    try:
                        memories.append((await asyncio.to_thread(self.duckdb.get_memory, mid), None))
                        ids.add(mid)
                    except Exception:
                        continue

        evidence: list[Evidence] = []
        for i, (memory, relevance) in enumerate(memories, start=1):
            mid = str(memory.memory_id)
            disputed = [
                c["event_id"] for c in open_conflicts if mid in (c["memory_id_a"], c["memory_id_b"])
            ]
            evidence.append(
                Evidence(
                    label=f"E{i}",
                    memory_id=mid,
                    content=memory.content,
                    source=describe_source(memory),
                    relevance=relevance,
                    memory_type=_value(memory.memory_type),
                    provenance=_value(memory.provenance),
                    disputed_by=disputed,
                )
            )
        return evidence, open_conflicts

    async def check(self, requirement: str, *, agent_id: str | None = None, context: str | None = None) -> CheckResult:
        if not requirement or not requirement.strip():
            raise ValueError("requirement cannot be empty")
        evidence, conflicts = await self.gather_evidence(requirement, agent_id=agent_id)

        if not evidence:
            return CheckResult(
                requirement=requirement,
                verdict="no_evidence",
                confidence=1.0,
                summary="No stored memory is relevant to this requirement.",
                supporting=[],
                conflicting=[],
                gaps=[requirement],
                open_contradictions=[],
                evidence=[],
                judged_by="retrieval",
            )

        if self.llm is None:
            return CheckResult(
                requirement=requirement,
                verdict="needs_review",
                confidence=0.0,
                summary="Relevant evidence found; no language model is configured to judge it.",
                supporting=[],
                conflicting=[],
                gaps=[],
                open_contradictions=conflicts,
                evidence=evidence,
                judged_by="retrieval",
            )

        return await self._judge(requirement, context, evidence, conflicts)

    async def check_many(self, requirements: list[str], *, agent_id: str | None = None, context: str | None = None) -> list[CheckResult]:
        semaphore = asyncio.Semaphore(4)

        async def _one(req: str) -> CheckResult:
            async with semaphore:
                return await self.check(req, agent_id=agent_id, context=context)

        return list(await asyncio.gather(*(_one(r) for r in requirements)))

    async def _judge(
        self,
        requirement: str,
        context: str | None,
        evidence: list[Evidence],
        conflicts: list[dict[str, Any]],
    ) -> CheckResult:
        lines = []
        for e in evidence:
            tags = [e.memory_type.lower()]
            if e.source:
                tags.append(f"source: {e.source}")
            if e.disputed_by:
                tags.append("DISPUTED")
            lines.append(f"{e.label} ({'; '.join(tags)}):\n{e.content}")
        user = f"Requirement:\n{requirement}\n\n"
        if context:
            user += f"Context from the client conversation:\n{context}\n\n"
        user += "Evidence:\n" + "\n\n".join(lines)

        try:
            reply = await self.llm.complete_json(system=JUDGE_PROMPT, user=user, max_tokens=1500)  # type: ignore[union-attr]
        except Exception as exc:
            logger.exception("check | judge call failed")
            return CheckResult(
                requirement=requirement,
                verdict="needs_review",
                confidence=0.0,
                summary=f"Evidence found but the judgement failed: {exc}",
                supporting=[],
                conflicting=[],
                gaps=[],
                open_contradictions=conflicts,
                evidence=evidence,
                judged_by="retrieval",
            )

        by_label = {e.label: e for e in evidence}

        def findings(key: str) -> list[Finding]:
            out = []
            for item in reply.get(key) or []:
                if not isinstance(item, dict):
                    continue
                e = by_label.get(str(item.get("label", "")).strip())
                if e is None:
                    continue  # invented citation: discard
                out.append(Finding(memory_id=e.memory_id, label=e.label, reason=str(item.get("reason", ""))[:500], source=e.source))
            return out

        supporting, conflicting = findings("supporting"), findings("conflicting")
        verdict = str(reply.get("verdict", "")).strip().lower()
        if verdict not in VERDICTS:
            verdict = "needs_review"
        try:
            confidence = max(0.0, min(1.0, float(reply.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        summary = str(reply.get("summary", ""))[:1000]
        gaps = [str(g)[:300] for g in (reply.get("gaps") or []) if str(g).strip()]

        # Guard rails: a verdict must be backed by the citations that survived validation.
        if verdict in ("supported", "partially_supported") and not supporting:
            verdict, summary = "needs_review", "The model claimed support without valid citations. " + summary
        if verdict == "contradicted" and not conflicting and not conflicts:
            verdict, summary = "needs_review", "The model claimed a conflict without valid citations. " + summary
        disputed_support = [f for f in supporting if by_label[f.label].disputed_by]
        if verdict == "supported" and disputed_support:
            verdict = "needs_review"
            summary = "Supporting facts are disputed by other stored facts; a human must resolve them first. " + summary

        return CheckResult(
            requirement=requirement,
            verdict=verdict,
            confidence=confidence,
            summary=summary,
            supporting=supporting,
            conflicting=conflicting,
            gaps=gaps,
            open_contradictions=conflicts,
            evidence=evidence,
            judged_by="llm",
        )
