from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import UUID

import duckdb
import orjson

from aimemoryos.core.config import config
from aimemoryos.core.exceptions import (
    DuplicateMemoryError,
    InvalidLifecycleTransitionError,
    MemoryNotFoundError,
)
from aimemoryos.memory.episodic import EpisodicMemory
from aimemoryos.memory.models import BaseMemory, LifecycleStateEnum, MemoryTypeEnum
from aimemoryos.memory.procedural import ProceduralMemory
from aimemoryos.memory.semantic import SemanticMemory
from aimemoryos.memory.working import WorkingMemory

DB_PATH = Path(config.data_dir) / "memory.duckdb"
SCHEMA_VERSION = 2

MEMORY_CLASSES: dict[str, type[BaseMemory]] = {
    MemoryTypeEnum.EPISODIC.value: EpisodicMemory,
    MemoryTypeEnum.WORKING.value: WorkingMemory,
    MemoryTypeEnum.SEMANTIC.value: SemanticMemory,
    MemoryTypeEnum.PROCEDURAL.value: ProceduralMemory,
}

# Allowed lifecycle moves. STALE -> ACTIVE lets a human reinstate a fact that
# was superseded by mistake when resolving a contradiction.
LEGAL_TRANSITIONS: dict[str, set[str]] = {
    "ACTIVE": {"STALE"},
    "STALE": {"ARCHIVED", "ACTIVE"},
    "ARCHIVED": {"PRUNED"},
    "PRUNED": set(),
}

# ============================================================
# SCHEMA
# One DuckDB file per tenant, so no tenant column is needed:
# isolation is physical, not a WHERE clause.
# ============================================================

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS schema_info (
        key VARCHAR PRIMARY KEY,
        value VARCHAR NOT NULL
    )
    """,
    # Every memory, whole, as validated JSON (payload) plus the columns
    # that queries filter or sort on.
    """
    CREATE TABLE IF NOT EXISTS memories (
        memory_id        VARCHAR PRIMARY KEY,
        memory_type      VARCHAR NOT NULL,
        agent_id         VARCHAR NOT NULL,
        content          TEXT NOT NULL,
        sha256           VARCHAR NOT NULL,
        document_id      VARCHAR,
        lifecycle_state  VARCHAR NOT NULL,
        provenance       VARCHAR NOT NULL,
        importance_score DOUBLE NOT NULL,
        access_count     INTEGER NOT NULL,
        created_at       TIMESTAMP NOT NULL,
        last_accessed_at TIMESTAMP NOT NULL,
        decay_anchor     TIMESTAMP NOT NULL,
        payload          JSON NOT NULL
    )
    """,
    # Structured facts (subject, relation, object) for SemanticMemory.
    """
    CREATE TABLE IF NOT EXISTS facts (
        memory_id      VARCHAR PRIMARY KEY,
        entity         VARCHAR NOT NULL,
        entity_key     VARCHAR NOT NULL,
        relation       VARCHAR NOT NULL,
        object_value   VARCHAR NOT NULL,
        value_type     VARCHAR NOT NULL,
        numeric_value  DOUBLE,
        unit           VARCHAR,
        cardinality    VARCHAR NOT NULL,
        confidence     DOUBLE NOT NULL,
        valid_from     VARCHAR,
        valid_to       VARCHAR,
        superseded_by  VARCHAR,
        contradicted_by JSON NOT NULL
    )
    """,
    # Hallucination firewall: hypotheses and imagined content, kept apart
    # from facts until a human approves or rejects them.
    """
    CREATE TABLE IF NOT EXISTS isolated_memories (
        memory_id   VARCHAR PRIMARY KEY,
        memory_type VARCHAR NOT NULL,
        agent_id    VARCHAR NOT NULL,
        content     TEXT NOT NULL,
        provenance  VARCHAR NOT NULL,
        created_at  TIMESTAMP NOT NULL,
        payload     JSON NOT NULL
    )
    """,
    # Every embedding is kept so the vector index can be rebuilt exactly.
    """
    CREATE TABLE IF NOT EXISTS embeddings (
        memory_id VARCHAR PRIMARY KEY,
        model     VARCHAR NOT NULL,
        vector    FLOAT[] NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        document_id VARCHAR PRIMARY KEY,
        agent_id    VARCHAR NOT NULL,
        sha256      VARCHAR NOT NULL,
        title       VARCHAR,
        source      VARCHAR,
        chunk_count INTEGER NOT NULL,
        created_at  TIMESTAMP NOT NULL,
        metadata    JSON NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS contradictions (
        event_id    VARCHAR PRIMARY KEY,
        memory_id_a VARCHAR NOT NULL,
        memory_id_b VARCHAR NOT NULL,
        entity      VARCHAR NOT NULL,
        relation    VARCHAR NOT NULL,
        object_a    VARCHAR NOT NULL,
        object_b    VARCHAR NOT NULL,
        severity    DOUBLE NOT NULL,
        reason      VARCHAR NOT NULL,
        resolved    BOOLEAN NOT NULL,
        resolution  VARCHAR,
        created_at  TIMESTAMP NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id)",
    "CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type)",
    "CREATE INDEX IF NOT EXISTS idx_memories_state ON memories(lifecycle_state)",
    "CREATE INDEX IF NOT EXISTS idx_memories_sha ON memories(sha256)",
    "CREATE INDEX IF NOT EXISTS idx_memories_doc ON memories(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_facts_key ON facts(entity_key, relation)",
    "CREATE INDEX IF NOT EXISTS idx_documents_sha ON documents(sha256)",
]


# ============================================================
# HELPERS
# ============================================================


def json_dumps(value: Any) -> str:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS, default=str).decode()


def json_loads(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    return orjson.loads(value)


def coerce_uuid(value: UUID | str) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


def enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _utc_naive(value: datetime) -> datetime:
    """DuckDB TIMESTAMP is naive; store everything as UTC."""
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _utc_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


class DuckDBStore:
    """
    Materialised memory state for ONE tenant.

    Thread-safe: a single connection guarded by a lock. DuckDB allows one
    writer process per file, so run one memory-service process per tenant
    folder (or move to Postgres, planned behind this interface).
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.db_path))
        self._lock = threading.RLock()

    # ---------------------------------------------------------
    # connection helpers
    # ---------------------------------------------------------

    def _connect(self) -> duckdb.DuckDBPyConnection:
        # Kept for backwards compatibility with callers that use cursors.
        return self._conn.cursor()

    def _exec(self, sql: str, params: list[Any] | None = None) -> duckdb.DuckDBPyConnection:
        with self._lock:
            return self._conn.execute(sql, params or [])

    def _fetchall(self, sql: str, params: list[Any] | None = None) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params or []).fetchall()

    def _fetchone(self, sql: str, params: list[Any] | None = None) -> tuple | None:
        with self._lock:
            return self._conn.execute(sql, params or []).fetchone()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ping(self) -> bool:
        return self._fetchone("SELECT 1") == (1,)

    # ---------------------------------------------------------
    # schema
    # ---------------------------------------------------------

    def initialise(self) -> None:
        with self._lock:
            legacy = self._conn.execute(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_name = 'memories' AND column_name = 'schema_version'"
            ).fetchone()[0]
            if legacy:
                raise RuntimeError(
                    f"{self.db_path} was created by aimemoryos 0.2 and uses the old schema. "
                    "Point AIMEMORYOS_DATA_DIR at a new folder and re-ingest your documents."
                )
            for statement in SCHEMA:
                self._conn.execute(statement)
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_info VALUES ('schema_version', ?)",
                [str(SCHEMA_VERSION)],
            )

    # ---------------------------------------------------------
    # dedup + documents
    # ---------------------------------------------------------

    async def content_hash_exists(self, *, agent_id: str | None = None, content_hash: str) -> bool:
        """True if this tenant already holds a document or chunk with this hash.

        Dedup is tenant-wide on purpose: if the AI CEO and customer care both
        upload the same price list, it is stored once.
        """

        def _check() -> bool:
            doc = self._fetchone("SELECT 1 FROM documents WHERE sha256 = ? LIMIT 1", [content_hash])
            if doc:
                return True
            row = self._fetchone(
                "SELECT 1 FROM memories WHERE sha256 = ? AND lifecycle_state <> 'PRUNED' LIMIT 1",
                [content_hash],
            )
            return row is not None

        return await asyncio.to_thread(_check)

    def insert_document(
        self,
        *,
        document_id: str,
        agent_id: str,
        sha256: str,
        chunk_count: int,
        title: str | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._exec(
            "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                document_id,
                agent_id,
                sha256,
                title,
                source,
                chunk_count,
                _utc_naive(datetime.now(timezone.utc)),
                json_dumps(metadata or {}),
            ],
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        row = self._fetchone(
            "SELECT document_id, agent_id, sha256, title, source, chunk_count, created_at, metadata "
            "FROM documents WHERE document_id = ?",
            [document_id],
        )
        if row is None:
            return None
        return {
            "document_id": row[0],
            "agent_id": row[1],
            "sha256": row[2],
            "title": row[3],
            "source": row[4],
            "chunk_count": row[5],
            "created_at": _utc_aware(row[6]),
            "metadata": json_loads(row[7]),
        }

    def document_by_sha(self, sha256: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT document_id FROM documents WHERE sha256 = ? LIMIT 1", [sha256])
        return self.get_document(row[0]) if row else None

    def memory_ids_for_document(self, document_id: str) -> list[UUID]:
        rows = self._fetchall("SELECT memory_id FROM memories WHERE document_id = ?", [document_id])
        return [coerce_uuid(r[0]) for r in rows]

    def delete_document_record(self, document_id: str) -> None:
        self._exec("DELETE FROM documents WHERE document_id = ?", [document_id])

    # ---------------------------------------------------------
    # writes
    # ---------------------------------------------------------

    def insert_memory(
        self,
        memory: BaseMemory,
        *,
        embedding: list[float] | None = None,
        embedding_model: str | None = None,
    ) -> None:
        """Inserts a memory (and its embedding / fact row) in one transaction."""
        memory_id = str(memory.memory_id)
        payload = memory.model_dump(mode="json")
        document_id = (memory.metadata or {}).get("document_id")

        with self._lock:
            conn = self._conn
            conn.execute("BEGIN TRANSACTION")
            try:
                if conn.execute("SELECT 1 FROM memories WHERE memory_id = ?", [memory_id]).fetchone():
                    raise DuplicateMemoryError(f"Memory already exists: {memory_id}")

                conn.execute(
                    "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        memory_id,
                        enum_value(memory.memory_type),
                        memory.agent_id,
                        memory.content,
                        memory.sha256,
                        str(document_id) if document_id else None,
                        enum_value(memory.lifecycle_state),
                        enum_value(memory.provenance),
                        memory.importance_score,
                        memory.access_count,
                        _utc_naive(memory.created_at),
                        _utc_naive(memory.last_accessed_at),
                        _utc_naive(memory.decay_anchor),
                        json_dumps(payload),
                    ],
                )

                if isinstance(memory, SemanticMemory):
                    meta = memory.metadata or {}
                    conn.execute(
                        "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            memory_id,
                            memory.entity,
                            meta.get("entity_key") or memory.entity.strip().lower(),
                            memory.relation,
                            memory.object_value,
                            meta.get("value_type") or "text",
                            meta.get("numeric_value"),
                            meta.get("unit"),
                            meta.get("cardinality") or "single",
                            memory.confidence,
                            meta.get("valid_from"),
                            meta.get("valid_to"),
                            None,
                            json_dumps([str(x) for x in memory.contradicted_by]),
                        ],
                    )

                if embedding is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                        [memory_id, embedding_model or "unknown", [float(x) for x in embedding]],
                    )

                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def insert_isolated_memory(self, memory: BaseMemory) -> None:
        self._exec(
            "INSERT INTO isolated_memories VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                str(memory.memory_id),
                enum_value(memory.memory_type),
                memory.agent_id,
                memory.content,
                enum_value(memory.provenance),
                _utc_naive(memory.created_at),
                json_dumps(memory.model_dump(mode="json")),
            ],
        )

    def delete_memory(self, memory_id: UUID | str) -> bool:
        """Deletes a memory from every table. Returns True if anything was deleted."""
        mid = str(memory_id)
        with self._lock:
            conn = self._conn
            conn.execute("BEGIN TRANSACTION")
            try:
                existed = bool(
                    conn.execute("SELECT 1 FROM memories WHERE memory_id = ?", [mid]).fetchone()
                    or conn.execute("SELECT 1 FROM isolated_memories WHERE memory_id = ?", [mid]).fetchone()
                )
                for table in ("facts", "embeddings", "memories", "isolated_memories"):
                    conn.execute(f"DELETE FROM {table} WHERE memory_id = ?", [mid])
                conn.execute("COMMIT")
                return existed
            except Exception as exc:
                conn.execute("ROLLBACK")
                raise RuntimeError(f"Failed to delete memory {mid}: {exc}") from exc

    # ---------------------------------------------------------
    # reads
    # ---------------------------------------------------------

    _SELECT = (
        "SELECT m.memory_id, m.memory_type, m.lifecycle_state, m.importance_score, m.access_count, "
        "m.last_accessed_at, m.decay_anchor, m.payload, f.contradicted_by "
        "FROM memories m LEFT JOIN facts f ON f.memory_id = m.memory_id"
    )

    @staticmethod
    def _row_to_memory(row: tuple) -> BaseMemory:
        payload = json_loads(row[7])
        payload.update(
            {
                "lifecycle_state": row[2],
                "importance_score": row[3],
                "access_count": row[4],
                "last_accessed_at": _utc_aware(row[5]),
                "decay_anchor": _utc_aware(row[6]),
            }
        )
        if row[8] is not None:
            payload["contradicted_by"] = json_loads(row[8])
        cls = MEMORY_CLASSES.get(row[1], BaseMemory)
        return cls.model_validate(payload)

    def get_memory(self, memory_id: UUID | str) -> BaseMemory:
        row = self._fetchone(f"{self._SELECT} WHERE m.memory_id = ?", [str(memory_id)])
        if row is None:
            raise MemoryNotFoundError(f"Memory not found: {memory_id}")
        return self._row_to_memory(row)

    def get_memories_by_ids_sync(
        self,
        memory_ids: list[UUID],
        agent_id: str | None = None,
    ) -> list[BaseMemory]:
        if not memory_ids:
            return []
        placeholders = ", ".join(["?"] * len(memory_ids))
        sql = f"{self._SELECT} WHERE m.memory_id IN ({placeholders})"
        params: list[Any] = [str(m) for m in memory_ids]
        if agent_id is not None:
            sql += " AND m.agent_id = ?"
            params.append(agent_id)
        return [self._row_to_memory(r) for r in self._fetchall(sql, params)]

    async def get_memories_by_ids(
        self,
        *,
        memory_ids: list[UUID],
        agent_id: str | None = None,
    ) -> list[BaseMemory]:
        """Batch fetch. agent_id=None returns memories written by any agent of this tenant."""
        return await asyncio.to_thread(self.get_memories_by_ids_sync, memory_ids, agent_id)

    def get_active_memories(self, agent_id: str | None = None, limit: int = 100) -> list[BaseMemory]:
        sql = f"{self._SELECT} WHERE m.lifecycle_state = 'ACTIVE'"
        params: list[Any] = []
        if agent_id is not None:
            sql += " AND m.agent_id = ?"
            params.append(agent_id)
        sql += " ORDER BY m.importance_score DESC LIMIT ?"
        params.append(limit)
        return [self._row_to_memory(r) for r in self._fetchall(sql, params)]

    def searchable_texts(self) -> list[tuple[str, str, str, str]]:
        """(memory_id, content, agent_id, memory_type) for every ACTIVE, searchable memory."""
        return [
            tuple(r)
            for r in self._fetchall(
                "SELECT memory_id, content, agent_id, memory_type FROM memories "
                "WHERE lifecycle_state = 'ACTIVE' AND memory_type <> 'WORKING'"
            )
        ]

    def iter_embeddings(self) -> Iterator[tuple[UUID, list[float], dict[str, Any]]]:
        rows = self._fetchall(
            "SELECT e.memory_id, e.vector, m.agent_id, m.memory_type, m.lifecycle_state "
            "FROM embeddings e JOIN memories m ON m.memory_id = e.memory_id"
        )
        for r in rows:
            yield coerce_uuid(r[0]), list(r[1]), {
                "agent_id": r[2],
                "memory_type": r[3],
                "lifecycle_state": r[4],
            }

    def get_embeddings(self, memory_ids: list[UUID | str]) -> dict[str, list[float]]:
        if not memory_ids:
            return {}
        placeholders = ", ".join(["?"] * len(memory_ids))
        rows = self._fetchall(
            f"SELECT memory_id, vector FROM embeddings WHERE memory_id IN ({placeholders})",
            [str(m) for m in memory_ids],
        )
        return {r[0]: list(r[1]) for r in rows}

    def write_version(self) -> int:
        """Changes whenever searchable content changes (used to invalidate caches)."""
        row = self._fetchone(
            "SELECT COUNT(*), COALESCE(SUM(hash(memory_id || lifecycle_state)), 0) FROM memories"
        )
        return hash((row[0], row[1]))

    def counts(self) -> dict[str, int]:
        row = self._fetchone(
            "SELECT "
            "(SELECT COUNT(*) FROM memories), "
            "(SELECT COUNT(*) FROM memories WHERE lifecycle_state = 'ACTIVE' AND memory_type <> 'WORKING'), "
            "(SELECT COUNT(*) FROM embeddings), "
            "(SELECT COUNT(*) FROM facts), "
            "(SELECT COUNT(*) FROM isolated_memories), "
            "(SELECT COUNT(*) FROM documents), "
            "(SELECT COUNT(*) FROM contradictions WHERE NOT resolved)"
        )
        keys = ["memories", "searchable", "embeddings", "facts", "hypotheses", "documents", "open_contradictions"]
        return dict(zip(keys, (int(x) for x in row)))

    def projection_exists(self, *, memory_id: UUID) -> bool:
        return self._fetchone("SELECT 1 FROM memories WHERE memory_id = ?", [str(memory_id)]) is not None

    def projection_count(self, *, agent_id: str | None = None) -> int:
        if agent_id is None:
            return int(self._fetchone("SELECT COUNT(*) FROM memories")[0])
        return int(self._fetchone("SELECT COUNT(*) FROM memories WHERE agent_id = ?", [agent_id])[0])

    # ---------------------------------------------------------
    # access + lifecycle
    # ---------------------------------------------------------

    def update_access_metadata(self, memory_id: UUID | str) -> None:
        now = _utc_naive(datetime.now(timezone.utc))
        self._exec(
            "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ?, decay_anchor = ? "
            "WHERE memory_id = ?",
            [now, now, str(memory_id)],
        )

    def touch_many(self, memory_ids: list[UUID]) -> None:
        if not memory_ids:
            return
        now = _utc_naive(datetime.now(timezone.utc))
        placeholders = ", ".join(["?"] * len(memory_ids))
        self._exec(
            "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? "
            f"WHERE memory_id IN ({placeholders})",
            [now, *[str(m) for m in memory_ids]],
        )

    def apply_lifecycle_transition(self, memory_id: UUID | str, new_state: LifecycleStateEnum | str) -> None:
        target = str(enum_value(new_state))
        with self._lock:
            row = self._conn.execute(
                "SELECT lifecycle_state FROM memories WHERE memory_id = ?", [str(memory_id)]
            ).fetchone()
            if row is None:
                raise MemoryNotFoundError(f"Memory not found: {memory_id}")
            if target not in LEGAL_TRANSITIONS[row[0]]:
                raise InvalidLifecycleTransitionError(f"Illegal transition {row[0]} -> {target}")
            self._conn.execute(
                "UPDATE memories SET lifecycle_state = ? WHERE memory_id = ?", [target, str(memory_id)]
            )

    # ---------------------------------------------------------
    # facts
    # ---------------------------------------------------------

    def facts(
        self,
        *,
        entity_key: str | None = None,
        relation: str | None = None,
        active_only: bool = True,
    ) -> list[SemanticMemory]:
        sql = (
            f"{self._SELECT} JOIN facts f2 ON f2.memory_id = m.memory_id WHERE 1=1"
        )
        params: list[Any] = []
        if entity_key is not None:
            sql += " AND f2.entity_key = ?"
            params.append(entity_key)
        if relation is not None:
            sql += " AND f2.relation = ?"
            params.append(relation)
        if active_only:
            sql += " AND m.lifecycle_state = 'ACTIVE'"
        sql += " ORDER BY m.created_at"
        return [self._row_to_memory(r) for r in self._fetchall(sql, params)]  # type: ignore[misc]

    def set_superseded_by(self, memory_id: UUID | str, superseded_by: UUID | str | None) -> None:
        self._exec(
            "UPDATE facts SET superseded_by = ? WHERE memory_id = ?",
            [str(superseded_by) if superseded_by else None, str(memory_id)],
        )

    def update_field(self, *, memory_id: UUID | str, field_name: str, value: Any) -> None:
        if field_name != "contradicted_by":
            raise ValueError(f"update_field does not support {field_name!r}")
        self._exec(
            "UPDATE facts SET contradicted_by = ? WHERE memory_id = ?",
            [json_dumps([str(x) for x in value]), str(memory_id)],
        )

    # ---------------------------------------------------------
    # contradictions
    # ---------------------------------------------------------

    def insert_contradiction(self, event: dict[str, Any]) -> None:
        self._exec(
            "INSERT OR REPLACE INTO contradictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                event["event_id"],
                event["memory_id_a"],
                event["memory_id_b"],
                event["entity"],
                event["relation"],
                event["object_a"],
                event["object_b"],
                float(event["severity"]),
                event["reason"],
                bool(event.get("resolved", False)),
                event.get("resolution"),
                _utc_naive(datetime.now(timezone.utc)),
            ],
        )

    def contradiction_exists(self, memory_id_a: str, memory_id_b: str) -> bool:
        return (
            self._fetchone(
                "SELECT 1 FROM contradictions WHERE (memory_id_a = ? AND memory_id_b = ?) "
                "OR (memory_id_a = ? AND memory_id_b = ?) LIMIT 1",
                [memory_id_a, memory_id_b, memory_id_b, memory_id_a],
            )
            is not None
        )

    def list_contradictions(self, *, resolved: bool | None = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT event_id, memory_id_a, memory_id_b, entity, relation, object_a, object_b, "
            "severity, reason, resolved, resolution, created_at FROM contradictions"
        )
        params: list[Any] = []
        if resolved is not None:
            sql += " WHERE resolved = ?"
            params.append(resolved)
        sql += " ORDER BY severity DESC, created_at DESC"
        keys = [
            "event_id", "memory_id_a", "memory_id_b", "entity", "relation", "object_a",
            "object_b", "severity", "reason", "resolved", "resolution", "created_at",
        ]
        out = []
        for row in self._fetchall(sql, params):
            item = dict(zip(keys, row))
            item["created_at"] = _utc_aware(item["created_at"])
            out.append(item)
        return out

    def get_contradiction(self, event_id: str) -> dict[str, Any] | None:
        for item in self.list_contradictions(resolved=None):
            if item["event_id"] == event_id:
                return item
        return None

    def resolve_contradiction(self, event_id: str, resolution: str) -> None:
        self._exec(
            "UPDATE contradictions SET resolved = TRUE, resolution = ? WHERE event_id = ?",
            [resolution, event_id],
        )

    # ---------------------------------------------------------
    # hypotheses (firewall)
    # ---------------------------------------------------------

    def list_isolated(self) -> list[BaseMemory]:
        rows = self._fetchall("SELECT memory_type, payload FROM isolated_memories ORDER BY created_at")
        return [MEMORY_CLASSES.get(r[0], BaseMemory).model_validate(json_loads(r[1])) for r in rows]

    def get_isolated(self, memory_id: UUID | str) -> BaseMemory:
        row = self._fetchone(
            "SELECT memory_type, payload FROM isolated_memories WHERE memory_id = ?", [str(memory_id)]
        )
        if row is None:
            raise MemoryNotFoundError(f"Hypothesis not found: {memory_id}")
        return MEMORY_CLASSES.get(row[0], BaseMemory).model_validate(json_loads(row[1]))

    def delete_isolated(self, memory_id: UUID | str) -> None:
        self._exec("DELETE FROM isolated_memories WHERE memory_id = ?", [str(memory_id)])
