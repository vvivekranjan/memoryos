from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _default_data_dir() -> str:
    # Never default to a path inside the installed package (site-packages):
    # it is read-only on many systems and is wiped on reinstall.
    return str(Path.home() / ".aimemoryos")


class MemoryConfig:
    """
    Runtime configuration.

    Every field can be overridden by an environment variable named
    AIMEMORYOS_<FIELD_NAME_UPPERCASE>, or by keyword argument. Environment
    variables win over keyword arguments so deployments can reconfigure a
    service without code changes.
    """

    data_dir: str = _default_data_dir()

    # Embeddings
    embedding_model: str = "all-mpnet-base-v2"
    default_dimension: int = 768

    # Chunking (token estimates; 1 token ~= 4 chars)
    chunk_size: int = 300
    chunk_overlap: int = 50
    min_chunk_size: int = 10

    # Ingestion privacy: "off" keeps text as written (business documents need
    # prices, invoice numbers and names); "redact" masks SSNs, valid card
    # numbers, emails and formatted phone numbers before storage.
    pii_mode: str = "off"

    # Retrieval
    rrf_k: int = 60
    vector_weight: float = 1.0
    lexical_weight: float = 1.0
    graph_weight: float = 0.3
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 30
    # How long a search waits for the re-ranker model to load before falling
    # back to fusion ranking (the model keeps loading in the background).
    rerank_load_wait_seconds: float = 15.0
    rerank_score_timeout_seconds: float = 20.0
    # Minimum relevance (0..1) for a memory to count as evidence in check().
    evidence_min_relevance: float = 0.35

    # Tenancy
    default_agent_id: str = "default"
    default_tenant_id: str = "default"

    # Decay
    episodic_decay_rate: float = 0.1
    semantic_decay_rate: float = 0.01

    # Graph (optional)
    graph_enabled: bool = True
    falkordb_host: str = "127.0.0.1"
    falkordb_port: int = 6379

    # LLM (OpenRouter) for fact extraction and requirement checks
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "anthropic/claude-sonnet-5.5"
    llm_timeout_seconds: float = 60.0

    def __init__(self, **kwargs: Any):
        env = os.environ.get
        for key, default in self._defaults().items():
            raw = env(f"AIMEMORYOS_{key.upper()}")
            if raw is None and key == "openrouter_api_key":
                raw = env("OPENROUTER_API_KEY")
            val: Any = raw if raw is not None else kwargs.get(key, default)
            # bool must be checked before int: bool is a subclass of int.
            if isinstance(default, bool):
                val = val if isinstance(val, bool) else str(val).strip().lower() in ("true", "1", "yes", "on")
            elif isinstance(default, int):
                val = int(val)
            elif isinstance(default, float):
                val = float(val)
            setattr(self, key, val)

        if self.pii_mode not in ("off", "redact"):
            raise ValueError("AIMEMORYOS_PII_MODE must be 'off' or 'redact'")

    @classmethod
    def _defaults(cls) -> dict[str, Any]:
        return {
            name: value
            for name, value in vars(cls).items()
            if not name.startswith("_")
            and not callable(value)
            and not isinstance(value, (classmethod, staticmethod))
        }


config = MemoryConfig()
