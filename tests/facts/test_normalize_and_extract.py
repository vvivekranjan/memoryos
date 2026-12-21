from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from aimemoryos.facts.extractor import LLMFactExtractor, evidence_in_text, value_in_evidence
from aimemoryos.facts.normalize import (
    normalize_entity,
    normalize_relation,
    parse_value,
    values_equivalent,
)
from aimemoryos.llm.client import LLMError, OpenRouterClient, parse_json_object


@pytest.mark.parametrize(
    "a,b",
    [
        ("$5,000", "USD 5000"),
        ("$5k", "5,000 dollars"),
        ("€1.250.000", "EUR 1,250,000"),
        ("4 weeks", "28 days"),
        ("15%", "15 percent"),
        ("2026-03-01", "1 March 2026"),
        ("March 2026", "2026-03"),
        ("Yes", "available"),
        ("6 developers", "6 developer"),
    ],
)
def test_equivalent_values(a: str, b: str):
    assert values_equivalent(parse_value(a), parse_value(b))


@pytest.mark.parametrize(
    "a,b",
    [
        ("$5,000", "$8,000"),
        ("$5,000", "$5,020"),
        ("1991", "1995"),
        ("$5,000", "EUR 5000"),
        ("4 weeks", "6 weeks"),
        ("2026-03-01", "2026-04-01"),
        ("yes", "no"),
        ("Python", "Java"),
    ],
)
def test_different_values(a: str, b: str):
    assert not values_equivalent(parse_value(a), parse_value(b))


def test_entity_and_relation_keys():
    assert normalize_entity("Acme, Inc.") == normalize_entity("ACME") == "acme"
    assert normalize_relation("Delivery Time") == normalize_relation("deliveryTime") == "delivery_time"


def test_decimal_and_thousands_separators():
    assert parse_value("$5,000.50").number == pytest.approx(5000.5)
    assert parse_value("3,5 %").number == pytest.approx(3.5)
    assert parse_value("1,250,000 users").number == pytest.approx(1_250_000)


def test_evidence_checks():
    text = "A standard website build costs $5,000 and takes 4 weeks."
    assert evidence_in_text("website build costs $5,000", text)
    assert not evidence_in_text("website build costs $3,000", text)
    assert value_in_evidence("$5,000", "money", "website build costs $5,000")
    assert not value_in_evidence("$50,000", "money", "website build costs $5,000")
    assert value_in_evidence("4 weeks", "duration", "takes 4 weeks")


class _ScriptedLLM:
    def __init__(self, facts):
        self.facts = facts

    async def complete_json(self, *, system, user, max_tokens=2000):
        return {"facts": self.facts}


def test_extractor_drops_unverifiable_and_marks_ungrounded():
    text = "A standard website build costs $5,000 and takes 4 weeks."
    llm = _ScriptedLLM(
        [
            {"entity": "Website build", "relation": "price", "value": "$5,000", "value_type": "money",
             "evidence": "website build costs $5,000"},
            {"entity": "Website build", "relation": "delivery_time", "value": "6 weeks", "value_type": "duration",
             "evidence": "takes 4 weeks"},
            {"entity": "Acme", "relation": "headcount", "value": "50", "value_type": "number",
             "evidence": "Acme has 50 employees"},
            "not a fact",
        ]
    )
    facts = asyncio.run(LLMFactExtractor(llm).extract(text))
    assert [(f.relation, f.grounded) for f in facts] == [("price", True), ("delivery_time", False)]


def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure: {"a": 2} done') == {"a": 2}
    with pytest.raises(LLMError):
        parse_json_object("no json here")


def test_openrouter_client_retries_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["temperature"] == 0 and body["model"] == "test/model"
        assert request.headers["Authorization"] == "Bearer k"
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    async def _run():
        client = OpenRouterClient(api_key="k", model="test/model", transport=httpx.MockTransport(handler))
        import aimemoryos.llm.client as mod

        original = mod.asyncio.sleep

        async def no_sleep(_):
            return None

        mod.asyncio.sleep = no_sleep
        try:
            return await client.complete_json(system="s", user="u")
        finally:
            mod.asyncio.sleep = original
            await client.aclose()

    assert asyncio.run(_run()) == {"ok": True}
    assert calls["n"] == 2


def test_openrouter_client_does_not_retry_auth_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    async def _run():
        client = OpenRouterClient(api_key="k", model="m", transport=httpx.MockTransport(handler))
        try:
            await client.complete_json(system="s", user="u")
        finally:
            await client.aclose()

    with pytest.raises(LLMError, match="401"):
        asyncio.run(_run())
