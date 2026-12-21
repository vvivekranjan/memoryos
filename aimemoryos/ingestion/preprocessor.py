from __future__ import annotations

import asyncio
import re

from aimemoryos.core.config import config

_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Only numbers written like phone numbers: (512) 555-0199, 512-555-0199,
# +1 512 555 0199. A bare run of digits (invoice, amount) is never touched.
_PHONE = re.compile(
    r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])"
)
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _redact_cards(text: str) -> str:
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return "[CARD REDACTED]"
        return m.group(0)

    return _CARD_CANDIDATE.sub(repl, text)


def normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces within lines but keep paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class Preprocessor:
    """
    Normalises text before chunking.

    pii_mode="off" (default) keeps text as written: business documents need
    prices, invoice numbers, names and contact details to be useful.
    pii_mode="redact" masks SSNs, Luhn-valid card numbers, emails and
    formatted phone numbers.
    """

    def __init__(self, pii_mode: str | None = None):
        self.pii_mode = pii_mode or config.pii_mode
        if self.pii_mode not in ("off", "redact"):
            raise ValueError("pii_mode must be 'off' or 'redact'")

    def clean_sync(self, text: str) -> str:
        cleaned = normalise_whitespace(text)
        if self.pii_mode == "redact":
            cleaned = _SSN.sub("[SSN REDACTED]", cleaned)
            cleaned = _redact_cards(cleaned)
            cleaned = _EMAIL.sub("[EMAIL REDACTED]", cleaned)
            cleaned = _PHONE.sub("[PHONE REDACTED]", cleaned)
        return cleaned

    async def clean(self, text: str) -> str:
        return await asyncio.to_thread(self.clean_sync, text)
