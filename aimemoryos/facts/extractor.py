from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from aimemoryos.facts.normalize import VALUE_TYPES, normalize_relation, parse_value, values_equivalent
from aimemoryos.llm.client import LLMClient

logger = logging.getLogger(__name__)

SUGGESTED_RELATIONS = {
    "offers_service": "a service the subject sells (multi)",
    "price": "price of a service or product (single, money)",
    "price_range": "a quoted range, value like '18000-24000 USD' (single, text)",
    "delivery_time": "how long delivery takes (single, duration)",
    "team_size": "number of people on a team (single, number)",
    "headcount": "number of employees (single, number)",
    "has_skill": "a skill or expertise the subject has (multi)",
    "uses_technology": "a technology the subject uses or supports (multi)",
    "available_from": "date capacity becomes free (single, date)",
    "capacity": "how much work can be taken on (single)",
    "located_in": "a location (multi)",
    "certification": "a held certification (multi)",
    "client_of": "a client relationship (multi)",
    "policy": "a stated policy (single, text)",
    "requires": "something a client or project requires (multi)",
    "budget": "a client's stated budget (single, money)",
    "deadline": "a client's deadline (single, date)",
    "payment_terms": "payment terms (single, text)",
}

SYSTEM_PROMPT = """You extract facts from business documents into a company's long-term memory.
An AI executive will make go/no-go decisions on client work using these facts, so precision matters more than recall.

Extract only atomic facts that the text states explicitly. Never infer, never generalise, never include opinions or marketing claims.

Return JSON: {"facts": [ ... ]} where each fact has:
- "entity": the most specific subject, written as in the text (for a service's price the entity is the service, e.g. "Website build", not the company)
- "entity_type": one of ORG, PERSON, SERVICE, PRODUCT, PROJECT, POLICY, OTHER
- "relation": snake_case predicate; prefer one of the suggested relations below when it fits
- "value": the object value exactly as stated (keep currency and units, e.g. "$5,000", "4 weeks")
- "value_type": one of money, number, percent, duration, date, boolean, text
- "unit": unit or currency if any, else null
- "cardinality": "single" if the subject can only have one value at a time (price, deadline, headcount), "multi" if many values are normal (skills, services, clients)
- "valid_from", "valid_to": ISO date (YYYY-MM-DD or YYYY-MM) only if the text states when the fact applies, else null
- "confidence": 1.0 for a plain statement, 0.6 for hedged wording ("about", "usually", "up to")
- "evidence": a VERBATIM quote from the text (max 300 characters) that contains the fact, copied character for character

Suggested relations:
{relations}

If the text holds no such facts, return {"facts": []}."""


@dataclass(slots=True)
class ExtractedFact:
    entity: str
    relation: str
    value: str
    value_type: str
    entity_type: str | None = None
    unit: str | None = None
    cardinality: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float = 1.0
    evidence: str = ""
    grounded: bool = True  # evidence found verbatim AND value appears in it


class FactExtractor(Protocol):
    async def extract(self, text: str, *, source: str | None = None) -> list[ExtractedFact]: ...


def _squash(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[\u2018\u2019\u201c\u201d\"'`]", "", text)
    return " ".join(text.split())


def evidence_in_text(evidence: str, text: str) -> bool:
    ev = _squash(evidence).rstrip(".…")
    return bool(ev) and ev in _squash(text)


def value_in_evidence(value: str, value_type: str | None, evidence: str) -> bool:
    """The stated value must actually appear in the quoted evidence."""
    parsed = parse_value(value, value_type)
    if parsed.kind == "text" or parsed.number is None:
        tokens = [t for t in re.findall(r"\w+", parsed.canonical) if len(t) > 2] or re.findall(r"\w+", parsed.canonical)
        ev = _squash(evidence)
        return bool(tokens) and sum(t in ev for t in tokens) >= max(1, (len(tokens) + 1) // 2)
    # numeric: some number-ish span of the evidence must parse to the same value
    for span in re.findall(r"[$€£₹¥]?\s?\d[\d,.]*\s*(?:%|[a-zA-Z]+(?:\s+[a-zA-Z]+)?)?", evidence):
        candidate = parse_value(span.strip(), parsed.kind)
        if values_equivalent(candidate, parsed):
            return True
        # tolerate unit phrasing the regex split ("5,000 USD per project")
        if candidate.number is not None and parsed.number is not None and abs(candidate.number - parsed.number) <= 1e-9 * max(1.0, abs(parsed.number)):
            return True
    return False


def _clean_fact(raw: dict[str, Any], text: str) -> ExtractedFact | None:
    try:
        entity = str(raw.get("entity") or "").strip()
        relation = normalize_relation(str(raw.get("relation") or ""))
        value = str(raw.get("value") or "").strip()
        if not entity or not relation or not value:
            return None
        value_type = str(raw.get("value_type") or "text").strip().lower()
        if value_type not in VALUE_TYPES:
            value_type = "text"
        cardinality = raw.get("cardinality")
        cardinality = cardinality if cardinality in ("single", "multi") else None
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", 1.0))))
        except (TypeError, ValueError):
            confidence = 0.6
        evidence = str(raw.get("evidence") or "").strip()[:500]
    except Exception:
        return None

    if not evidence or not evidence_in_text(evidence, text):
        logger.info("facts | dropped fact with unverifiable evidence: %s %s %s", entity, relation, value)
        return None

    return ExtractedFact(
        entity=entity,
        relation=relation,
        value=value,
        value_type=value_type,
        entity_type=(str(raw.get("entity_type")).upper() if raw.get("entity_type") else None),
        unit=(str(raw["unit"]) if raw.get("unit") else None),
        cardinality=cardinality,
        valid_from=(str(raw["valid_from"]) if raw.get("valid_from") else None),
        valid_to=(str(raw["valid_to"]) if raw.get("valid_to") else None),
        confidence=confidence,
        evidence=evidence,
        grounded=value_in_evidence(value, value_type, evidence),
    )


class LLMFactExtractor:
    """Fact extraction with an LLM, verified against the source text."""

    def __init__(self, llm: LLMClient, *, max_facts_per_chunk: int = 40):
        self.llm = llm
        self.max_facts = max_facts_per_chunk
        relations = "\n".join(f"- {k}: {v}" for k, v in SUGGESTED_RELATIONS.items())
        self.system_prompt = SYSTEM_PROMPT.replace("{relations}", relations)

    async def extract(self, text: str, *, source: str | None = None) -> list[ExtractedFact]:
        user = (f"Source: {source}\n\n" if source else "") + f"Text:\n<<<\n{text}\n>>>"
        reply = await self.llm.complete_json(system=self.system_prompt, user=user, max_tokens=4000)
        raw_facts = reply.get("facts", [])
        if not isinstance(raw_facts, list):
            return []
        facts: list[ExtractedFact] = []
        for raw in raw_facts[: self.max_facts]:
            if isinstance(raw, dict):
                fact = _clean_fact(raw, text)
                if fact is not None:
                    facts.append(fact)
        return facts
