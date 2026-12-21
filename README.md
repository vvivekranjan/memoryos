# AIMemoryOS

A long-term memory layer for AI agents. Each tenant (company) gets its own isolated memory of documents, conversations, structured facts and procedures. Agents can search that memory with citations, check a requirement against it, and see which stored facts contradict each other.

It is built to be the memory behind an AI decision-maker, so it favours being correct and auditable over being clever:

- Every retrieved passage carries its source, and every fact links back to the text it came from.
- AI-generated conclusions are held behind a firewall until a human approves them.
- Conflicting facts are flagged for a human, never silently overwritten.

## Features

- **Per-tenant isolation**: each tenant has its own database, vector index and event log in its own folder (`<data_dir>/tenants/<tenant_id>/`). One tenant's data cannot appear in another tenant's results.
- **Hybrid retrieval**:
  - Vector search (sentence-transformers + FAISS) and BM25 keyword search, which finds exact names, invoice numbers and amounts, merged with reciprocal-rank fusion.
  - Optional graph expansion (FalkorDB).
  - A cross-encoder re-ranker that produces a calibrated relevance score (0–1); `min_relevance` drops weak matches.
- **Structured facts**: `add_fact()` stores facts as (entity, relation, value). With an LLM configured, facts are also extracted from ingested documents.
  - Each extracted fact must quote its source verbatim, or it is dropped.
  - A fact whose value does not appear in its quote becomes a hypothesis that awaits human approval.
  - Values are normalised, so "$5,000" and "USD 5000" are the same fact.
- **Contradiction detection**: a new fact is compared with existing facts.
  - A conflict is recorded when a single-valued relation (price, deadline, headcount) gets a different value for an overlapping period.
  - Multi-valued relations (skills, services) and values valid in different periods are not conflicts.
  - A human resolves each conflict with `resolve_contradiction()`.
- **`check(requirement)`**: gathers evidence, including both sides of any open dispute, and asks the LLM to judge using only that evidence.
  - Returns `supported`, `partially_supported`, `contradicted`, `no_evidence` or `needs_review`, with cited memories and gaps.
  - Invented citations are discarded.
  - A "supported" verdict that rests on disputed facts is downgraded to `needs_review`.
- **Hallucination firewall**: hypothesised or imagined memories (for example an AI's own assessment) are stored apart and never retrieved until `approve_hypothesis()`.
- **Durable storage**:
  - DuckDB is the source of truth, embeddings included.
  - The FAISS index is a persisted cache that rebuilds itself from DuckDB if it is missing or out of date.
  - Every change is written to an append-only SQLite event log; `snapshot()` exports it.
- **Ingestion**:
  - File types: text, PDF, Word, PowerPoint, Markdown, CSV and JSON.
  - Document-level deduplication.
  - Paragraph- and sentence-aware chunking with exact source offsets.
  - Optional PII redaction (`AIMEMORYOS_PII_MODE=redact`).
  - An ingest is all-or-nothing.

## Installation

Python 3.12 is required.

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

The embedding model (`all-mpnet-base-v2`) and the re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded from Hugging Face the first time they are used.

## Quickstart

```python
import asyncio
from aimemoryos.agents.memory_client import MemoryClient

async def main():
    memory = MemoryClient(tenant_id="acme", agent_id="sales-agent")

    # Documents and files
    await memory.ingest(content="A standard website build costs $5,000 and takes 4 weeks.", title="Price list")
    await memory.ingest_file(path="capabilities.pdf")

    # Structured facts (conflicts are detected automatically)
    await memory.add_fact(entity="Website build", relation="price", value="$5,000", source="Price list 2026")
    result = await memory.add_fact(entity="Website build", relation="price", value="$8,000", source="Old proposal")
    print(result.contradictions)            # -> one contradiction, severity 1.0

    # Search with citations
    found = await memory.retrieve(query="How much is a website?", min_relevance=0.35)
    print(found.context.text)               # [Memory 1 | id=... | source=Price list, part 1 | relevance=0.91] ...

    # Can we meet this requirement? (needs an LLM key)
    verdict = await memory.check("Build a website for under $6,000 within 5 weeks")
    print(verdict.verdict, verdict.supporting, verdict.gaps)

    # Human decisions
    for c in memory.list_contradictions():
        memory.resolve_contradiction(event_id=c["event_id"], keep="a", resolved_by="ops@acme.com")

    memory.close()

asyncio.run(main())
```

Running many tenants in one service:

```python
from aimemoryos.core.runtime import TenantRegistry
registry = TenantRegistry()                 # shares the embedding model across tenants
client = MemoryClient(runtime=registry.get("acme"))
```

## Configuration

Settings are read from `AIMEMORYOS_<NAME>` environment variables. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `AIMEMORYOS_DATA_DIR` | `~/.aimemoryos` | Where tenant data is stored |
| `OPENROUTER_API_KEY` | (unset) | Enables fact extraction and LLM judgement in `check()` |
| `AIMEMORYOS_LLM_MODEL` | `anthropic/claude-sonnet-5.5` | OpenRouter model id |
| `AIMEMORYOS_RERANK_ENABLED` | `true` | Cross-encoder re-ranking |
| `AIMEMORYOS_EVIDENCE_MIN_RELEVANCE` | `0.35` | Minimum relevance for evidence in `check()` |
| `AIMEMORYOS_GRAPH_ENABLED` | `true` | Use FalkorDB if reachable (optional) |
| `AIMEMORYOS_PII_MODE` | `off` | `redact` masks emails, phones, card numbers, SSNs |
| `AIMEMORYOS_EMBEDDING_MODEL` | `all-mpnet-base-v2` | Changing it needs a new data dir |

Without an API key, everything except fact extraction and LLM judgement still works. `check()` then returns the evidence with the verdict `needs_review`.

## Project layout

- `agents/`: `MemoryClient` (the SDK), context builder and sessions.
- `core/`: configuration, and `runtime.py`, which builds one tenant's stores, plus `TenantRegistry`.
- `ingestion/`: file extraction, preprocessing, deduplication, chunking and the pipeline.
- `retrieval/`: vector, keyword (BM25) and graph retrieval, fusion, re-ranking and context assembly.
- `facts/`: fact extraction, value normalisation and the fact service.
- `reasoning/`: `check()`, which judges a requirement against stored evidence.
- `graph/`: FalkorDB ontology, traversal and contradiction detection.
- `storage/`: DuckDB, FAISS, the SQLite event log, the hallucination firewall and the orchestrator.
- `llm/`: the OpenRouter client (any object with `complete_json()` can replace it).

## Upgrading from 0.2

Version 0.3 changes the storage layout.
- Data now lives in per-tenant folders under `~/.aimemoryos` instead of inside the package folder.
- The DuckDB schema changed.
- Existing 0.2 data is not migrated: re-ingest your source documents.

## Development

```bash
pytest -q
```

The tests run offline: they use a small fake embedder and do not need FalkorDB or an API key.
