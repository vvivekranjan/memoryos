"""
Normalisation of fact parts so that equal things compare equal.

"$5,000", "USD 5k" and "5000 dollars" are the same money amount;
"Acme Inc." and "ACME" are the same entity; "Delivery Time" and
"delivery_time" are the same relation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_CORP_SUFFIXES = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co", "company",
    "plc", "gmbh", "llp", "lp", "pvt", "pte", "sa", "ag", "bv",
}

_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY"}
_CURRENCY_WORDS = {
    "usd": "USD", "dollar": "USD", "dollars": "USD", "us$": "USD",
    "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
    "inr": "INR", "rupee": "INR", "rupees": "INR", "rs": "INR",
    "jpy": "JPY", "yen": "JPY", "cad": "CAD", "aud": "AUD",
}
_MULTIPLIERS = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_DURATION_DAYS = {
    "hour": 1 / 24, "hours": 1 / 24, "hr": 1 / 24, "hrs": 1 / 24,
    "day": 1, "days": 1, "business day": 1.4, "business days": 1.4,
    "week": 7, "weeks": 7, "wk": 7, "wks": 7,
    "month": 30.44, "months": 30.44, "mo": 30.44,
    "year": 365.25, "years": 365.25, "yr": 365.25, "yrs": 365.25,
}
_MONTHS = {
    m: i
    for i, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
         ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
         ("oct", "october"), ("nov", "november"), ("dec", "december")],
        start=1,
    )
    for m in names
}
_TRUE = {"yes", "true", "y", "available", "supported", "offered", "included"}
_FALSE = {"no", "false", "n", "unavailable", "not available", "not supported", "not offered", "excluded", "none"}

VALUE_TYPES = ("money", "number", "percent", "duration", "date", "boolean", "text")

_NUMBER = r"(\d+(?:[.,]\d+)*)"


@dataclass(frozen=True, slots=True)
class NormalizedValue:
    kind: str
    number: float | None
    unit: str | None
    canonical: str

    def display(self) -> str:
        return self.canonical


def normalize_entity(name: str) -> str:
    text = re.sub(r"[^\w\s&-]", " ", name.casefold())
    words = [w for w in text.split() if w not in _CORP_SUFFIXES]
    return " ".join(words) or name.strip().casefold()


def normalize_relation(relation: str) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", relation.strip())
    text = re.sub(r"[^a-z0-9]+", "_", text.casefold())
    return text.strip("_")


def _to_float(raw: str) -> float:
    """
    "5,000.50" -> 5000.5   (commas are thousands when a dot is present)
    "1,250,000" -> 1250000 (comma groups of three are thousands)
    "3,5" -> 3.5           (a lone comma otherwise is a decimal comma)
    "1.250.000" -> 1250000 (several dots are thousands)
    "4.5" -> 4.5
    """
    if "," in raw and "." in raw:
        return float(raw.replace(",", ""))
    if "," in raw:
        groups = raw.split(",")
        if all(len(g) == 3 for g in groups[1:]):
            return float("".join(groups))
        return float(raw.replace(",", "."))
    if raw.count(".") > 1:
        return float(raw.replace(".", ""))
    return float(raw)


def _fmt(number: float) -> str:
    return f"{number:.6g}" if abs(number) < 1e15 else str(number)


def _parse_money(text: str) -> NormalizedValue | None:
    t = text.strip().casefold().replace("us$", "$")
    currency = None
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in t:
            currency = code
            t = t.replace(sym, " ")
    m = re.search(_NUMBER + r"\s*(k|m|mn|b|bn|thousand|million|billion)?\b", t)
    if m is None:
        return None
    for word, code in _CURRENCY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", t):
            currency = currency or code
    if currency is None:
        return None
    number = _to_float(m.group(1)) * _MULTIPLIERS.get(m.group(2) or "", 1)
    return NormalizedValue("money", number, currency, f"{currency} {_fmt(number)}")


def _parse_duration(text: str) -> NormalizedValue | None:
    t = text.strip().casefold()
    m = re.fullmatch(_NUMBER + r"\s*(?:-|to)?\s*(?:\d+(?:\.\d+)?)?\s*(business days?|hours?|hrs?|hr|days?|weeks?|wks?|wk|months?|mo|years?|yrs?|yr)", t)
    if m is None:
        return None
    days = _to_float(m.group(1)) * _DURATION_DAYS[m.group(2)]
    return NormalizedValue("duration", days, "days", f"{_fmt(days)} days")


def _parse_percent(text: str) -> NormalizedValue | None:
    m = re.fullmatch(_NUMBER + r"\s*(%|percent|per cent)", text.strip().casefold())
    if m is None:
        return None
    number = _to_float(m.group(1))
    return NormalizedValue("percent", number, "%", f"{_fmt(number)}%")


def _parse_date(text: str) -> NormalizedValue | None:
    t = text.strip().casefold().replace(",", " ")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), m.group(3)
    else:
        m = re.fullmatch(r"(?:(\d{1,2})\s+)?([a-z]+)\.?\s+(?:(\d{1,2})\s+)?(\d{4})", " ".join(t.split()))
        if m is None or m.group(2) not in _MONTHS:
            return None
        y, mo, d = int(m.group(4)), _MONTHS[m.group(2)], m.group(1) or m.group(3)
    try:
        if d:
            value = date(y, mo, int(d))
            return NormalizedValue("date", float(value.toordinal()), "day", value.isoformat())
        date(y, mo, 1)
        return NormalizedValue("date", float(y * 12 + mo), "month", f"{y:04d}-{mo:02d}")
    except ValueError:
        return None


def _parse_number(text: str) -> NormalizedValue | None:
    t = text.strip().casefold()
    m = re.fullmatch(r"(?:about|approx\.?|approximately|around|~)?\s*" + _NUMBER + r"\s*(k|m|mn|b|bn|thousand|million|billion)?\s*([a-z][a-z ]*)?", t)
    if m is None:
        return None
    number = _to_float(m.group(1)) * _MULTIPLIERS.get(m.group(2) or "", 1)
    unit = (m.group(3) or "").strip() or None
    if unit and unit.endswith("s") and len(unit) > 3:
        unit = unit[:-1]
    return NormalizedValue("number", number, unit, f"{_fmt(number)}{' ' + unit if unit else ''}")


def _parse_boolean(text: str) -> NormalizedValue | None:
    t = " ".join(text.strip().casefold().split())
    if t in _TRUE:
        return NormalizedValue("boolean", 1.0, None, "true")
    if t in _FALSE:
        return NormalizedValue("boolean", 0.0, None, "false")
    return None


def _text(text: str) -> NormalizedValue:
    t = " ".join(re.sub(r"[^\w\s%$.-]", " ", text.casefold()).split())
    return NormalizedValue("text", None, None, t)


_PARSERS = {
    "money": _parse_money,
    "duration": _parse_duration,
    "percent": _parse_percent,
    "date": _parse_date,
    "boolean": _parse_boolean,
    "number": _parse_number,
}


def parse_value(text: str, hint: str | None = None) -> NormalizedValue:
    """Parse a fact value. The hint (from the extractor) is tried first."""
    text = str(text)
    if hint and hint in _PARSERS:
        parsed = _PARSERS[hint](text)
        if parsed is not None:
            return parsed
    for kind in ("money", "percent", "duration", "date", "boolean", "number"):
        parsed = _PARSERS[kind](text)
        if parsed is not None:
            return parsed
    return _text(text)


def values_equivalent(a: NormalizedValue, b: NormalizedValue, rel_tol: float = 1e-9) -> bool:
    """True only when the two values certainly mean the same thing."""
    if a.kind != b.kind:
        return False
    if a.kind == "text":
        if a.canonical == b.canonical:
            return True
        # plural/singular only ("website" vs "websites")
        return a.canonical.rstrip("s") == b.canonical.rstrip("s")
    if a.unit != b.unit:
        return False
    if a.number is None or b.number is None:
        return a.canonical == b.canonical
    scale = max(abs(a.number), abs(b.number), 1e-9)
    return abs(a.number - b.number) / scale <= rel_tol
