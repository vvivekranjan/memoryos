from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,'][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or that the this to was were will with "
    "we our you your they their do does did can".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Numbers keep their digits: '$5,000' -> '5000', 'v2.1' -> 'v2.1'."""
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        token = raw.replace(",", "").replace("'", "")
        if token.endswith("."):
            token = token[:-1]
        if token and token not in _STOPWORDS:
            tokens.append(token)
    return tokens


@dataclass(slots=True)
class LexicalHit:
    memory_id: str
    score: float


class BM25Index:
    """Okapi BM25 over one tenant's searchable memories."""

    def __init__(self, rows: Iterable[tuple[str, str, str, str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.agents: list[str] = []
        self.types: list[str] = []
        self.lengths: list[int] = []
        self.term_freqs: list[Counter] = []
        self.postings: dict[str, list[int]] = defaultdict(list)

        for memory_id, content, agent_id, memory_type in rows:
            tokens = tokenize(content)
            doc = len(self.ids)
            self.ids.append(str(memory_id))
            self.agents.append(agent_id)
            self.types.append(memory_type)
            self.lengths.append(len(tokens))
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf:
                self.postings[term].append(doc)

        n = len(self.ids)
        self.avg_len = (sum(self.lengths) / n) if n else 0.0
        self.idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5)) for term, docs in self.postings.items()
        }

    def __len__(self) -> int:
        return len(self.ids)

    def search(
        self,
        query: str,
        top_k: int,
        *,
        agent_id: str | None = None,
        memory_types: set[str] | None = None,
    ) -> list[LexicalHit]:
        terms = set(tokenize(query))
        if not terms or not self.ids:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc in self.postings[term]:
                if agent_id is not None and self.agents[doc] != agent_id:
                    continue
                if memory_types is not None and self.types[doc] not in memory_types:
                    continue
                tf = self.term_freqs[doc][term]
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc] / (self.avg_len or 1))
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [LexicalHit(memory_id=self.ids[doc], score=score) for doc, score in ranked]


class LexicalRetriever:
    """
    Keeps a BM25 index in step with the tenant's DuckDB store.

    The index is rebuilt lazily when the store's write version changes, so
    reads after writes always see new content.
    """

    def __init__(self, rows_loader: Callable[[], list[tuple[str, str, str, str]]], version: Callable[[], int]):
        self._load_rows = rows_loader
        self._version = version
        self._index: BM25Index | None = None
        self._index_version: int | None = None
        self._lock = threading.Lock()

    def _current(self) -> BM25Index:
        version = self._version()
        with self._lock:
            if self._index is None or version != self._index_version:
                self._index = BM25Index(self._load_rows())
                self._index_version = version
            return self._index

    def search(
        self,
        query: str,
        top_k: int,
        *,
        agent_id: str | None = None,
        memory_types: set[str] | None = None,
    ) -> list[LexicalHit]:
        return self._current().search(query, top_k, agent_id=agent_id, memory_types=memory_types)
