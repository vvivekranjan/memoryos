from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from aimemoryos.core.exceptions import IngestionError

MAX_FILE_BYTES = 50 * 1024 * 1024
TEXT_EXTENSIONS = {".txt", ".md", ".json", ".csv"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx", ".pptx"}


def _docx_text(path: str) -> str:
    import docx  # python-docx

    document = docx.Document(path)
    parts: list[str] = [p.text for p in document.paragraphs if p.text.strip()]
    # Tables carry prices and specs in business documents; keep them as rows.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _pptx_text(path: str) -> str:
    from pptx import Presentation  # python-pptx

    slides: list[str] = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        lines: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
        if lines:
            slides.append(f"Slide {number}\n" + "\n".join(lines))
    return "\n\n".join(slides)


class MultimodalRouter:
    """
    Extracts text from files.

    Text passed to the ingestion API is always treated as text. Files are
    only read through extract_file()/extract_bytes(), never inferred from
    content, so a message that happens to equal a file name cannot make the
    service read that file.
    """

    def __init__(self, pdf_loader, allowed_root: str | Path | None = None):
        self.pdf_loader = pdf_loader
        self.allowed_root = Path(allowed_root).resolve() if allowed_root else None

    async def route_and_extract(self, source: str) -> str:
        """Backwards-compatible: raw text is returned unchanged."""
        return str(source)

    async def extract_file(self, path: str | Path) -> str:
        resolved = Path(path).resolve()
        if self.allowed_root is not None and not resolved.is_relative_to(self.allowed_root):
            raise IngestionError(f"File is outside the allowed folder {self.allowed_root}")
        return await self._extract_path(resolved)

    async def _extract_path(self, resolved: Path) -> str:
        if not resolved.is_file():
            raise IngestionError(f"File not found: {resolved}")
        if resolved.stat().st_size > MAX_FILE_BYTES:
            raise IngestionError("File size exceeds 50MB limit")

        ext = resolved.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise IngestionError(
                f"Unsupported file type {ext!r}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if ext == ".pdf":
            return await self.pdf_loader.extract_text(str(resolved))
        if ext == ".docx":
            return await asyncio.to_thread(_docx_text, str(resolved))
        if ext == ".pptx":
            return await asyncio.to_thread(_pptx_text, str(resolved))
        return await asyncio.to_thread(resolved.read_text, encoding="utf-8")

    async def extract_bytes(self, data: bytes, filename: str) -> str:
        """Extract text from an uploaded file's bytes."""
        if len(data) > MAX_FILE_BYTES:
            raise IngestionError("File size exceeds 50MB limit")
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise IngestionError(
                f"Unsupported file type {ext!r}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if ext in TEXT_EXTENSIONS:
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise IngestionError(f"{filename} is not valid UTF-8 text") from exc

        fd, tmp = tempfile.mkstemp(suffix=ext)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            return await self._extract_path(Path(tmp))
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
