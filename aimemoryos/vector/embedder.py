from __future__ import annotations

from sentence_transformers import SentenceTransformer
from typing import List

import numpy as np
import asyncio
import threading

from aimemoryos.core.interfaces import Embedder as BaseEmbedder
from aimemoryos.core.config import MemoryConfig, config
from aimemoryos.utils.logger import get_logger

DEFAULT_DIMENSION = MemoryConfig.default_dimension

class EmbeddingError(Exception):
    """Base embedding error."""


class EmptyEmbeddingInputError(
    EmbeddingError
):
    """Raised when input empty."""


class EmbeddingDimensionError(
    EmbeddingError
):
    """Raised when embedding invalid."""

class Embedder(BaseEmbedder):
    """
    Embedding infrastructure.

    Responsibilities:
    - embedding generation
    - embedding normalization
    - embedding batching
    """

    def __init__(self, model_name: str | None = None, dimension: int | None = None):
        # Read the live config so AIMEMORYOS_EMBEDDING_MODEL is honoured.
        self.model_name = model_name or config.embedding_model
        self.model = None
        self.embedding_dimension = int(dimension or config.default_dimension)
        self._load_lock = threading.Lock()
        self._logger = get_logger(__name__, subsystem="vector.embedder")
        # defer heavy model loading until needed

    def _load_model(self):
        """Load the Sentence Transformer Model (once, thread-safe)."""

        with self._load_lock:
            if self.model is not None:
                return
            self._load_model_unlocked()

    def _load_model_unlocked(self):
        try:
            self._logger.info("loading model", extra={"model_name": self.model_name})
            model = SentenceTransformer(self.model_name)
            getter = getattr(model, "get_sentence_embedding_dimension", None) or getattr(
                model, "get_embedding_dimension"
            )
            dimension = int(getter())
            if dimension != self.embedding_dimension:
                raise EmbeddingDimensionError(
                    f"Model {self.model_name} produces {dimension}-dim vectors but the index expects "
                    f"{self.embedding_dimension}. Set AIMEMORYOS_DEFAULT_DIMENSION={dimension} and use a new data dir."
                )
            self.model = model
            self._logger.info("model loaded", extra={"embedding_dimension": self.embedding_dimension})
        except Exception as e:
            self._logger.exception("error loading model", extra={"model_name": self.model_name})
            raise
    
    async def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Batch embedding generation (async).

        Returns a numpy array of shape (n_texts, embedding_dim) with dtype float32.
        """

        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        for text in texts:
            self._validate_text(text)

        if self.model is None:
            # Lazy-load on first use, off the event loop (it takes seconds).
            await asyncio.to_thread(self._load_model)

        # Offload the blocking model.encode call to a thread.
        vectors = await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )

        arr = np.asarray(vectors, dtype=np.float32)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.shape[1] != self.embedding_dimension:
            raise EmbeddingDimensionError(
                f"Expected dimension {self.embedding_dimension}, got {arr.shape}"
            )

        return arr.astype(np.float32)
    
    async def embed_text(self, text: str) -> np.ndarray:
        """
        Single text embedding (async).
        """
        return (await self.generate_embeddings([text]))[0]
    
    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Wrapper for generate_embeddings to maintain compatibility.
        """
        return await self.generate_embeddings(texts)
    
    def dimension(self) -> int:
        """
        Return the embedding dimension.
        """
        return self.embedding_dimension
    
    # _prepare_embedding removed — generate_embeddings returns numpy arrays directly

    @staticmethod
    def _validate_text(
        text: str,
    ) -> None:
        
        if not isinstance(text, str):
            raise EmptyEmbeddingInputError(
                "Text must be string"
            )

        if not text.strip():
            raise EmptyEmbeddingInputError(
                "Text cannot be empty"
            )

