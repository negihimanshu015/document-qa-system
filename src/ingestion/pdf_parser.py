"""PDF ingestion: extract raw text and metadata from PDF bytes or paths."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Union
import logging

from pypdf import PdfReader

logger = logging.getLogger(__name__)


class PDFParserError(RuntimeError):
    """Raised when PDF parsing or validation fails."""


@dataclass(frozen=True, slots=True)
class ParsedPDF:
    """Raw result of parsing a single PDF."""

    full_text: str
    page_texts: tuple[str, ...]
    page_count: int
    title: str | None
    author: str | None
    subject: str | None

    @property
    def metadata_dict(self) -> dict[str, str | None]:
        return {
            "title": self.title,
            "author": self.author,
            "subject": self.subject,
        }


def parse_pdf(source: Union[bytes, Path]) -> ParsedPDF:
    """
    Extract text and metadata from a PDF.

    Accepts either raw bytes or a file path. Raises PDFParserError on invalid
    or unreadable input.
    """
    if isinstance(source, Path):
        if not source.is_file():
            raise PDFParserError(f"Not a file: {source}")
        reader = PdfReader(str(source))
    elif isinstance(source, bytes):
        if len(source) == 0:
            raise PDFParserError("Empty PDF bytes")
        reader = PdfReader(stream=io.BytesIO(source))
    else:
        raise PDFParserError(f"Expected bytes or Path, got {type(source).__name__}")

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text()
            page_texts.append(text if text is not None else "")
        except Exception as e:
            logger.warning("Page extraction failed: %s", e)
            page_texts.append("")

    full_text = "\n\n".join(page_texts)
    meta = reader.metadata or {}

    def get_meta(key: str) -> str | None:
        v = meta.get(key)
        return str(v).strip() if v else None

    return ParsedPDF(
        full_text=full_text,
        page_texts=tuple(page_texts),
        page_count=len(reader.pages),
        title=get_meta("/Title"),
        author=get_meta("/Author"),
        subject=get_meta("/Subject"),
    )
