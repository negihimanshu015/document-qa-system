"""PDF ingestion: extract raw text, tables, images, and metadata."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, List, Dict, Any, Tuple

import fitz  # PyMuPDF
import pdfplumber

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
    tables: List[Dict[str, Any]] = field(default_factory=list)
    images: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def metadata_dict(self) -> dict[str, str | None]:
        return {
            "title": self.title,
            "author": self.author,
            "subject": self.subject,
        }


def parse_pdf(source: Union[bytes, Path]) -> ParsedPDF:
    """
    Extract text, tables, images and metadata from a PDF.
    Uses pdfplumber for text/tables and PyMuPDF (fitz) for images.
    """
    pdf_bytes = b""
    if isinstance(source, Path):
        if not source.is_file():
            raise PDFParserError(f"Not a file: {source}")
        pdf_bytes = source.read_bytes()
    elif isinstance(source, bytes):
        pdf_bytes = source
        if len(pdf_bytes) == 0:
            raise PDFParserError("Empty PDF bytes")
    else:
        raise PDFParserError(f"Expected bytes or Path, got {type(source).__name__}")

    # 1. Text and Tables with pdfplumber
    page_texts: List[str] = []
    extracted_tables: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {}
    
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            metadata = pdf.metadata
            for i, page in enumerate(pdf.pages):
                # Text
                text = page.extract_text() or ""
                page_texts.append(text)
                
                # Tables
                try:
                    tables = page.extract_tables()
                    for table in tables:
                        extracted_tables.append({
                            "page": i + 1,
                            "data": table
                        })
                except Exception as e:
                    logger.warning(f"Failed to extract tables from page {i+1}: {e}")

    except Exception as e:
        logger.error("pdfplumber extraction failed: %s", e)
        raise PDFParserError(f"pdfplumber extraction failed: {e}") from e

    # 2. Images with PyMuPDF
    extracted_images: List[Dict[str, Any]] = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i in range(len(doc)):
            page = doc[i]
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image["ext"]
                extracted_images.append({
                    "page": i + 1,
                    "index": img_index,
                    "ext": ext,
                    "data": image_bytes # Binary data
                })
    except Exception as e:
        logger.warning("PyMuPDF image extraction failed: %s", e)
        # We don't fail the whole parse if images fail
    
    full_text = "\n\n".join(page_texts)
    
    title = metadata.get("Title") if metadata else None
    author = metadata.get("Author") if metadata else None
    subject = metadata.get("Subject") if metadata else None

    return ParsedPDF(
        full_text=full_text,
        page_texts=tuple(page_texts),
        page_count=len(page_texts),
        title=str(title) if title else None,
        author=str(author) if author else None,
        subject=str(subject) if subject else None,
        tables=extracted_tables,
        images=extracted_images
    )
