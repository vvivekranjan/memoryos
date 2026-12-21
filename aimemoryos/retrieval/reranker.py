from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Protocol, Sequence

from aimemoryos.core.config import config

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the query, in [0, 1]."""
        ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """
    Cross-encoder relevance scoring (query and passage read together).

    Much more precise than vector similarity for deciding whether a passage
    actually answers a question. Loaded lazily; if the model cannot be
    loaded (offline, no disk), scoring raises and the engine falls back to
    vector similarity.
    """

    def __init__(self, model_name: str | None = None, max_length: int = 512):
        self.model_name = model_name or config.rerank_model
        self.max_length = max_length
        self._model = None
        self._lock = threading.Lock()
        self._loader: threading.Thread | None = None
        self._failed = False

    # Loading happens in a background thread so a slow model download can
    # never block a search for longer than rerank_load_wait_seconds.
    def _load_in_background(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
            logger.info("reranker | loaded %s", self.model_name)
        except Exception:
            self._failed = True
            logger.exception("reranker | failed to load %s; searches use fusion ranking", self.model_name)

    def _start_loading(self) -> threading.Thread | None:
        with self._lock:
            if self._model is None and not self._failed and self._loader is None:
                self._loader = threading.Thread(target=self._load_in_background, name="reranker-load", daemon=True)
                self._loader.start()
            return self._loader

    def warmup(self) -> None:
        """Start loading the model now (call at service startup)."""
        self._start_loading()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def _score_sync(self, query: str, passages: Sequence[str]) -> list[float]:
        import torch

        logits = self._model.predict(  # type: ignore[union-attr]
            [(query, p) for p in passages],
            activation_fn=torch.nn.Identity(),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [_sigmoid(float(x)) for x in logits]

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._failed:
            raise RuntimeError("reranker unavailable")
        if self._model is None:
            loader = self._start_loading()
            if loader is not None:
                await asyncio.to_thread(loader.join, config.rerank_load_wait_seconds)
            if self._model is None:
                raise RuntimeError("reranker not ready yet")
        return await asyncio.wait_for(
            asyncio.to_thread(self._score_sync, query, passages),
            timeout=config.rerank_score_timeout_seconds,
        )
