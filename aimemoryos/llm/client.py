from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Protocol

import httpx

from aimemoryos.core.config import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    """Minimal interface memoryos needs from a language model. Swap in your model gateway here."""

    async def complete_json(self, *, system: str, user: str, max_tokens: int = 2000) -> dict[str, Any]: ...


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply (tolerates code fences and prose)."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"Model reply is not JSON: {text[:200]!r}")
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model reply is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("Model reply JSON must be an object")
    return value


class OpenRouterClient:
    """
    OpenRouter chat completions, temperature 0, JSON replies.

    Retries 429/5xx and network errors with exponential backoff. The API key
    comes from OPENROUTER_API_KEY / AIMEMORYOS_OPENROUTER_API_KEY and is
    never logged.
    """

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.api_key = api_key or config.openrouter_api_key
        if not self.api_key:
            raise LLMError("OpenRouter API key missing: set OPENROUTER_API_KEY")
        self.model = model or config.llm_model
        self.base_url = (base_url or config.openrouter_base_url).rstrip("/")
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=timeout or config.llm_timeout_seconds, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete_json(self, *, system: str, user: str, max_tokens: int = 2000) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "aimemoryos",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                if response.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                    raise LLMError(f"retryable status {response.status_code}")
                if response.status_code >= 400:
                    raise LLMError(f"OpenRouter error {response.status_code}: {response.text[:300]}")
                data = response.json()
                if "error" in data:
                    raise LLMError(f"OpenRouter error: {str(data['error'])[:300]}")
                content = data["choices"][0]["message"]["content"] or ""
                return parse_json_object(content)
            except (httpx.TransportError, LLMError) as exc:
                last_error = exc
                retryable = isinstance(exc, httpx.TransportError) or "retryable" in str(exc)
                if not retryable or attempt >= self.max_retries:
                    break
                delay = 2**attempt
                logger.warning("llm | attempt %d failed (%s); retrying in %ss", attempt + 1, exc, delay)
                await asyncio.sleep(delay)
        raise LLMError(f"OpenRouter request failed: {last_error}")


def default_llm_client() -> LLMClient | None:
    """The configured client, or None when no API key is set (features that need it are disabled)."""
    if not config.openrouter_api_key:
        return None
    return OpenRouterClient()
