"""
Contradiction detection between structured facts.

Two ACTIVE facts contradict when they share the same subject and relation,
the relation is single-valued (a price, a deadline, a headcount; not a
skill or a service, where many values are normal), their validity periods
overlap, and their values are not equivalent after normalisation.

Contradictions are flagged, never auto-resolved: both facts stay ACTIVE and
the conflict is surfaced to the AI CEO and to a human, who decides which
fact is right (resolve via MemoryClient.resolve_contradiction()).
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from itertools import combinations
from typing import TYPE_CHECKING, Any, Sequence

from aimemoryos.facts.normalize import normalize_entity, normalize_relation, parse_value, values_equivalent

if TYPE_CHECKING:
    from aimemoryos.graph.ontology import FalkorDBStore
    from aimemoryos.storage.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

#: Minimum severity to report. Severity = the lower of the two confidences,
#: so a contradiction between two confident facts is the most severe.
CONTRADICTION_SCORE_GATE: float = 0.05
ACTIVE_STATE: str = "ACTIVE"

#: Relations where several values at once are normal. Everything else is
#: treated as single-valued (a conflict is reported if values differ): when
#: in doubt, flag it for a human rather than miss it.
MULTI_VALUED_RELATIONS: frozenset[str] = frozenset(
    {
        "offers_service", "has_skill", "uses_technology", "certification", "client_of", "has_client",
        "located_in", "has_office_in", "speaks_language", "industry", "requires", "member", "has_member",
        "partner_of", "practice_area", "supports_platform", "integrates_with", "includes",
    }
)


class ContradictionResult:
    """One detected contradiction. memory_id_a is the suggested winner."""

    __slots__ = (
        "event_id", "memory_id_a", "memory_id_b", "entity", "relation",
        "object_a", "object_b", "score", "reason", "resolved", "created_at",
    )

    def __init__(
        self,
        memory_id_a: str,
        memory_id_b: str,
        entity: str,
        relation: str,
        object_a: str,
        object_b: str,
        score: float,
        reason: str = "",
    ) -> None:
        self.event_id = str(uuid.uuid4())
        self.memory_id_a = memory_id_a
        self.memory_id_b = memory_id_b
        self.entity = entity
        self.relation = relation
        self.object_a = object_a
        self.object_b = object_b
        self.score = round(score, 6)
        self.reason = reason
        self.resolved = False
        self.created_at = datetime.now(timezone.utc).isoformat()

    @property
    def severity(self) -> float:
        return self.score

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "memory_id_a": self.memory_id_a,
            "memory_id_b": self.memory_id_b,
            "entity": self.entity,
            "relation": self.relation,
            "object_a": self.object_a,
            "object_b": self.object_b,
            "score": self.score,
            "severity": self.score,
            "reason": self.reason,
            "resolved": self.resolved,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _normalise(value: str | None) -> str:
    return value.strip().lower() if value else ""


def _meta(memory: Any) -> dict[str, Any]:
    return getattr(memory, "metadata", None) or {}


def _is_active(memory: Any) -> bool:
    state = getattr(memory, "lifecycle_state", ACTIVE_STATE)
    if state is None:
        return True
    return str(getattr(state, "value", state)).upper() == ACTIVE_STATE


def _spo(memory: Any) -> tuple[str, str, str]:
    """(entity_key, relation, object) normalised."""
    entity = getattr(memory, "entity", None) or ""
    relation = getattr(memory, "relation", None) or ""
    return (
        _meta(memory).get("entity_key") or (normalize_entity(entity) if entity.strip() else ""),
        normalize_relation(relation) if relation.strip() else "",
        _normalise(getattr(memory, "object_value", None)),
    )


def _confidence(memory: Any) -> float:
    try:
        return max(0.0, min(1.0, float(getattr(memory, "confidence", 1.0))))
    except (TypeError, ValueError):
        return 1.0


def _contradiction_score(conf_a: float, conf_b: float) -> float:
    """Severity of a conflict: high only when BOTH sides are confident."""
    return min(conf_a, conf_b)


def _cardinality(memory: Any, relation: str) -> str:
    explicit = _meta(memory).get("cardinality")
    if explicit in ("single", "multi"):
        return explicit
    return "multi" if relation in MULTI_VALUED_RELATIONS else "single"


def _periods_overlap(a: Any, b: Any) -> bool:
    """Facts valid in non-overlapping periods (an old price and a new price) do not conflict."""
    a_from, a_to = _meta(a).get("valid_from"), _meta(a).get("valid_to")
    b_from, b_to = _meta(b).get("valid_from"), _meta(b).get("valid_to")
    if a_to and b_from and str(a_to) < str(b_from):
        return False
    if b_to and a_from and str(b_to) < str(a_from):
        return False
    return True


def _winner_key(memory: Any) -> tuple:
    created = getattr(memory, "created_at", None)
    return (
        str(_meta(memory).get("valid_from") or ""),
        _confidence(memory),
        created.isoformat() if isinstance(created, datetime) else str(created or ""),
    )


def _value_of(memory: Any):
    return parse_value(str(getattr(memory, "object_value", "")), _meta(memory).get("value_type"))


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


def _conflict_between(mem_a: Any, mem_b: Any) -> ContradictionResult | None:
    if not (_is_active(mem_a) and _is_active(mem_b)):
        return None
    entity_a, relation_a, _ = _spo(mem_a)
    entity_b, relation_b, _ = _spo(mem_b)
    if not entity_a or not relation_a or (entity_a, relation_a) != (entity_b, relation_b):
        return None
    if "multi" in (_cardinality(mem_a, relation_a), _cardinality(mem_b, relation_b)):
        return None
    if not _periods_overlap(mem_a, mem_b):
        return None

    value_a, value_b = _value_of(mem_a), _value_of(mem_b)
    if values_equivalent(value_a, value_b):
        return None

    score = _contradiction_score(_confidence(mem_a), _confidence(mem_b))
    if score < CONTRADICTION_SCORE_GATE:
        return None

    winner, loser = (mem_a, mem_b) if _winner_key(mem_a) >= _winner_key(mem_b) else (mem_b, mem_a)
    w_val, l_val = (value_a, value_b) if winner is mem_a else (value_b, value_a)
    reason = (
        f"Different values for '{relation_a}' of '{getattr(mem_a, 'entity', entity_a)}': "
        f"{getattr(winner, 'object_value', '')} vs {getattr(loser, 'object_value', '')}"
    )
    if w_val.kind == l_val.kind and w_val.number is not None and l_val.number is not None and w_val.unit == l_val.unit:
        base = max(abs(w_val.number), abs(l_val.number), 1e-9)
        reason += f" ({abs(w_val.number - l_val.number) / base:.0%} apart)"
    return ContradictionResult(
        memory_id_a=str(getattr(winner, "memory_id", "")),
        memory_id_b=str(getattr(loser, "memory_id", "")),
        entity=entity_a,
        relation=relation_a,
        object_a=_normalise(getattr(winner, "object_value", None)),
        object_b=_normalise(getattr(loser, "object_value", None)),
        score=score,
        reason=reason,
    )


def _find_contradictions(memories: Sequence[Any]) -> list[ContradictionResult]:
    """All pairwise contradictions in a set of facts (each pair reported once)."""
    results: list[ContradictionResult] = []
    seen: set[frozenset[str]] = set()
    for mem_a, mem_b in combinations(memories, 2):
        pair = frozenset({str(getattr(mem_a, "memory_id", "")), str(getattr(mem_b, "memory_id", ""))})
        if pair in seen:
            continue
        result = _conflict_between(mem_a, mem_b)
        if result is not None:
            seen.add(pair)
            results.append(result)
    return results


def find_conflicts_for(new_memory: Any, existing: Sequence[Any]) -> list[ContradictionResult]:
    """Contradictions between one new fact and existing facts (not among the existing ones)."""
    new_id = str(getattr(new_memory, "memory_id", ""))
    out = []
    for other in existing:
        if str(getattr(other, "memory_id", "")) == new_id:
            continue
        result = _conflict_between(new_memory, other)
        if result is not None:
            out.append(result)
    return out


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------


async def _write_contradiction_event(graph_store: "FalkorDBStore", event: ContradictionResult) -> None:
    """Mirror a contradiction into the graph (best effort; DuckDB is the record)."""
    if not graph_store or not getattr(graph_store, "_initialised", False):
        return
    cypher = """
        MERGE (e:ContradictionEvent {event_id: $event_id})
        SET e.memory_id_a = $memory_id_a,
            e.memory_id_b = $memory_id_b,
            e.score       = $score,
            e.resolved    = $resolved,
            e.created_at  = $created_at
    """
    try:
        await graph_store.graph.query(
            cypher,
            {
                "event_id": event.event_id,
                "memory_id_a": event.memory_id_a,
                "memory_id_b": event.memory_id_b,
                "score": event.score,
                "resolved": event.resolved,
                "created_at": event.created_at,
            },
        )
    except Exception as exc:
        logger.warning("contradiction | graph write failed | event_id=%s | %s", event.event_id, exc)


async def _update_contradicted_by(duckdb_store: "DuckDBStore", memory_id: str, other_memory_id: str) -> None:
    """Record on a fact which other fact contradicts it."""
    try:
        existing = duckdb_store.get_memory(memory_id)
        current = [str(x) for x in (getattr(existing, "contradicted_by", None) or [])]
        if other_memory_id in current:
            return
        current.append(other_memory_id)
        duckdb_store.update_field(memory_id=memory_id, field_name="contradicted_by", value=current)
    except Exception as exc:
        logger.warning("contradiction | contradicted_by update failed | memory_id=%s | %s", memory_id, exc)


async def _persist(
    events: list[ContradictionResult],
    graph_store: "FalkorDBStore" | None,
    duckdb_store: "DuckDBStore" | None,
) -> list[ContradictionResult]:
    persisted = []
    for event in events:
        if duckdb_store is not None:
            if duckdb_store.contradiction_exists(event.memory_id_a, event.memory_id_b):
                continue
            duckdb_store.insert_contradiction({**event.to_dict(), "severity": event.score})
            await _update_contradicted_by(duckdb_store, event.memory_id_a, event.memory_id_b)
            await _update_contradicted_by(duckdb_store, event.memory_id_b, event.memory_id_a)
        if graph_store is not None:
            await _write_contradiction_event(graph_store, event)
        persisted.append(event)
    return persisted


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


async def detect_and_flag(
    new_memory: Any,
    existing_memories: Sequence[Any],
    graph_store: "FalkorDBStore" | None = None,
    duckdb_store: "DuckDBStore" | None = None,
    **kwargs: Any,
) -> list[ContradictionResult]:
    """Check a new fact against existing facts and record any contradictions."""
    graph_store = graph_store or kwargs.get("kuzu_store")
    duckdb_store = duckdb_store or kwargs.get("duckdb")
    events = find_conflicts_for(new_memory, [m for m in existing_memories if _is_active(m)])
    persisted = await _persist(events, graph_store, duckdb_store)
    if persisted:
        logger.info(
            "contradiction | memory_id=%s contradictions=%d", getattr(new_memory, "memory_id", "?"), len(persisted)
        )
    return persisted


async def detect_for_cluster(
    cluster_memories: Sequence[Any],
    graph_store: "FalkorDBStore" | None = None,
    duckdb_store: "DuckDBStore" | None = None,
    **kwargs: Any,
) -> list[ContradictionResult]:
    """Check every pair of facts in a group (e.g. an audit of all facts)."""
    graph_store = graph_store or kwargs.get("kuzu_store")
    duckdb_store = duckdb_store or kwargs.get("duckdb")
    semantic = [
        m
        for m in cluster_memories
        if str(getattr(getattr(m, "memory_type", ""), "value", getattr(m, "memory_type", ""))).upper() == "SEMANTIC"
        and _is_active(m)
    ]
    if len(semantic) < 2:
        return []
    return await _persist(_find_contradictions(semantic), graph_store, duckdb_store)


async def flag_correction(
    superseded_memory: Any,
    corrected_memory: Any,
    graph_store: "FalkorDBStore" | None = None,
    duckdb_store: "DuckDBStore" | None = None,
    **kwargs: Any,
) -> ContradictionResult | None:
    """Record that a human corrected a fact (always reported, regardless of severity)."""
    graph_store = graph_store or kwargs.get("kuzu_store")
    duckdb_store = duckdb_store or kwargs.get("duckdb")
    sup_id = str(getattr(superseded_memory, "memory_id", ""))
    cor_id = str(getattr(corrected_memory, "memory_id", ""))
    if not sup_id or not cor_id:
        logger.warning("contradiction | flag_correction called with a missing memory_id")
        return None
    entity, relation, sup_object = _spo(superseded_memory)
    _, _, cor_object = _spo(corrected_memory)
    event = ContradictionResult(
        memory_id_a=cor_id,
        memory_id_b=sup_id,
        entity=entity,
        relation=relation,
        object_a=cor_object,
        object_b=sup_object,
        score=max(_contradiction_score(_confidence(superseded_memory), _confidence(corrected_memory)), CONTRADICTION_SCORE_GATE),
        reason="Corrected by a human",
    )
    await _persist([event], graph_store, duckdb_store)
    return event


async def mark_resolved(event_id: str, graph_store: "FalkorDBStore" | None = None, duckdb_store: "DuckDBStore" | None = None, resolution: str = "resolved") -> None:
    if duckdb_store is not None:
        duckdb_store.resolve_contradiction(event_id, resolution)
    if graph_store is None or not getattr(graph_store, "_initialised", False):
        return
    try:
        await graph_store.graph.query(
            "MATCH (e:ContradictionEvent {event_id: $event_id}) SET e.resolved = true", {"event_id": event_id}
        )
    except Exception as exc:
        logger.warning("contradiction | mark_resolved failed | event_id=%s | %s", event_id, exc)
