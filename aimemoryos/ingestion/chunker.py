from __future__ import annotations

import re
from dataclasses import dataclass

from aimemoryos.core.exceptions import ChunkingError, EmptyChunkError


@dataclass(slots=True)
class Chunk:
    """Atomic retrieval unit. start_char/end_char index into the cleaned text."""

    chunk_index: int
    content: str
    token_count: int
    char_count: int
    start_char: int
    end_char: int


@dataclass(slots=True)
class ChunkingResult:
    chunks: list[Chunk]
    total_chunks: int
    total_tokens: int
    overlap_tokens: int


@dataclass(slots=True)
class _Unit:
    start: int
    end: int
    tokens: int


# Sentence ends (., !, ? followed by whitespace) and line breaks are boundaries.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


class Chunker:
    """
    Paragraph- and sentence-aware chunker.

    - Never loses text: a short final chunk is merged into the previous one
      instead of being dropped.
    - Never exceeds chunk_size by more than one boundary unit: sentences
      longer than chunk_size are split on word boundaries, so nothing falls
      past the embedding model's input limit.
    - Chunk content is an exact slice of the input, so offsets are correct.
    """

    SENTENCE_SPLIT_REGEX = r"(?<=[.!?])\s+"

    def __init__(self, *, chunk_size: int = 300, overlap: int = 50, min_chunk_size: int = 10):
        if chunk_size <= 0:
            raise ChunkingError("chunk_size must be > 0")
        if overlap < 0:
            raise ChunkingError("overlap must be >= 0")
        if overlap >= chunk_size:
            raise ChunkingError("overlap must be < chunk_size")
        if min_chunk_size <= 0:
            raise ChunkingError("min_chunk_size must be > 0")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    # ------------------------------------------------------------------

    def chunk(self, content: str) -> ChunkingResult:
        self._validate_content(content)
        units = self._units(content)
        if not units:
            raise EmptyChunkError("No text to chunk")

        groups = self._group(units)
        groups = self._merge_small_tail(groups)

        chunks: list[Chunk] = []
        for i, group in enumerate(groups):
            start, end = group[0].start, group[-1].end
            text = content[start:end].strip()
            chunks.append(
                Chunk(
                    chunk_index=i,
                    content=text,
                    token_count=self._estimate_tokens(text),
                    char_count=len(text),
                    start_char=start,
                    end_char=end,
                )
            )

        return ChunkingResult(
            chunks=chunks,
            total_chunks=len(chunks),
            total_tokens=sum(c.token_count for c in chunks),
            overlap_tokens=self.overlap,
        )

    # ------------------------------------------------------------------

    def _units(self, text: str) -> list[_Unit]:
        spans: list[tuple[int, int]] = []
        cursor = 0
        for m in _BOUNDARY.finditer(text):
            spans.append((cursor, m.start()))
            cursor = m.end()
        spans.append((cursor, len(text)))

        units: list[_Unit] = []
        for start, end in spans:
            # trim whitespace while keeping exact offsets
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end:
                continue
            tokens = self._estimate_tokens(text[start:end])
            if tokens <= self.chunk_size:
                units.append(_Unit(start, end, tokens))
            else:
                units.extend(self._split_long(text, start, end))
        return units

    def _split_long(self, text: str, start: int, end: int) -> list[_Unit]:
        """Split an over-long sentence into word windows of at most chunk_size tokens."""
        out: list[_Unit] = []
        words = [(m.start() + start, m.end() + start) for m in re.finditer(r"\S+", text[start:end])]
        piece_start = None
        piece_end = None
        for w_start, w_end in words:
            if piece_start is None:
                piece_start, piece_end = w_start, w_end
                continue
            if self._estimate_tokens(text[piece_start:w_end]) > self.chunk_size:
                out.append(_Unit(piece_start, piece_end, self._estimate_tokens(text[piece_start:piece_end])))
                piece_start, piece_end = w_start, w_end
            else:
                piece_end = w_end
        if piece_start is not None:
            out.append(_Unit(piece_start, piece_end, self._estimate_tokens(text[piece_start:piece_end])))
        return out

    def _group(self, units: list[_Unit]) -> list[list[_Unit]]:
        groups: list[list[_Unit]] = []
        current: list[_Unit] = []
        tokens = 0
        for unit in units:
            if current and tokens + unit.tokens > self.chunk_size:
                groups.append(current)
                current = self._overlap_units(current)
                tokens = sum(u.tokens for u in current)
            current.append(unit)
            tokens += unit.tokens
        if current:
            groups.append(current)
        return groups

    def _overlap_units(self, units: list[_Unit]) -> list[_Unit]:
        kept: list[_Unit] = []
        running = 0
        for unit in reversed(units):
            if running + unit.tokens > self.overlap:
                break
            kept.insert(0, unit)
            running += unit.tokens
        # Always make progress: never carry the whole previous chunk forward.
        if len(kept) == len(units):
            kept = kept[1:]
        return kept

    def _merge_small_tail(self, groups: list[list[_Unit]]) -> list[list[_Unit]]:
        if len(groups) < 2:
            return groups
        tail = groups[-1]
        if sum(u.tokens for u in tail) >= self.min_chunk_size:
            return groups
        previous = groups[-2]
        seen = {(u.start, u.end) for u in previous}
        merged = previous + [u for u in tail if (u.start, u.end) not in seen]
        return groups[:-2] + [merged]

    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Lightweight deterministic estimate: 1 token ~= 4 chars."""
        return max(1, int(len(text) / 4))

    @staticmethod
    def _validate_content(content: str) -> None:
        if not isinstance(content, str):
            raise ChunkingError("Content must be string")
        if not content.strip():
            raise ChunkingError("Content cannot be empty")
