import json
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from config.settings import Settings
from src.api.dependencies import get_app_settings
from src.extraction.content_extractor import extract_content
from src.ingestion.pdf_parser import PDFParserError, ParsedPDF, parse_pdf

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_MB = 1024 * 1024
ALLOWED_CONTENT_TYPE = "application/pdf"
ALLOWED_EXTENSION = ".pdf"


def _save_parsed(doc_id: str, parsed: ParsedPDF, extracted: dict, storage_path: Path) -> None:
    path = storage_path / f"{doc_id}.json"
    payload = {
        "doc_id": doc_id,
        "title": parsed.title,
        "author": parsed.author,
        "subject": parsed.subject,
        "page_count": parsed.page_count,
        "full_text": parsed.full_text,
        "page_texts": list(parsed.page_texts),
        "abstract": extracted.get("abstract"),
        "sections": extracted.get("sections", []),
        "tables": extracted.get("tables", []),
        "references": extracted.get("references", []),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@router.post("/ingest", tags=["documents"])
async def ingest(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, str | int | None]:
    if not file.filename or not file.filename.lower().endswith(ALLOWED_EXTENSION):
        raise HTTPException(400, "Only PDF files are allowed")
    content_type = (file.content_type or "").strip().lower()
    if content_type and content_type != ALLOWED_CONTENT_TYPE:
        raise HTTPException(400, "Content-Type must be application/pdf")

    max_bytes = settings.max_file_size_mb * MAX_MB
    raw = await file.read()
    if len(raw) > max_bytes:
        raise HTTPException(400, f"File size exceeds {settings.max_file_size_mb} MB limit")

    try:
        parsed = parse_pdf(raw)
    except PDFParserError as e:
        logger.warning("PDF parse failed: %s", e)
        raise HTTPException(422, str(e)) from e

    extracted = extract_content(parsed)
    extracted_payload = {
        "abstract": extracted.abstract,
        "sections": [{"heading": s.heading, "content": s.content} for s in extracted.sections],
        "tables": list(extracted.tables),
        "references": list(extracted.references),
    }

    doc_id = str(uuid.uuid4())
    _save_parsed(doc_id, parsed, extracted_payload, settings.storage_path)
    logger.info("Ingested doc_id=%s pages=%s", doc_id, parsed.page_count)

    return {
        "doc_id": doc_id,
        "page_count": parsed.page_count,
        "title": parsed.title,
        "author": parsed.author,
    }
