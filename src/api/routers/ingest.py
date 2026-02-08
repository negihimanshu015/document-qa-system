import json
import logging
import uuid
from pathlib import Path


from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from config.settings import Settings
from src.api.dependencies import get_app_settings, get_document_store, get_embedding_model
from src.extraction.content_extractor import extract_content
from src.ingestion.pdf_parser import PDFParserError, ParsedPDF, parse_pdf
from src.storage.document_store import DocumentStore
from src.llm.embedding import EmbeddingModel

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_MB = 1024 * 1024
ALLOWED_CONTENT_TYPE = "application/pdf"
ALLOWED_EXTENSION = ".pdf"


@router.post("/ingest", tags=["documents"])
async def ingest(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    store: DocumentStore = Depends(get_document_store),
    embedding_model: EmbeddingModel = Depends(get_embedding_model),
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
    
    # Merge extracted tables from pdfplumber with regex-found tables
    # For now, we prioritze pdfplumber tables if available
    tables = parsed.tables if parsed.tables else list(extracted.tables)

    extracted_payload = {
        "abstract": extracted.abstract,
        "sections": [{"heading": s.heading, "content": s.content} for s in extracted.sections],
        "tables": tables,
        "references": list(extracted.references),
        "images": []
    }

    # Prepare chunks for embedding
    chunks = [text for text in parsed.page_texts if text.strip()]
    
    if not chunks:
         logger.warning("No text found in PDF to embed")
    
    embeddings = embedding_model.embed_batch(chunks)

    doc_id = str(uuid.uuid4())
    
    # Save artifacts (images)
    if parsed.images:
        image_metadata = []
        for img in parsed.images:
            img_filename = f"page_{img['page']}_img_{img['index']}.{img['ext']}"
            try:
                store.save_artifact(
                    doc_id=doc_id,
                    artifact_name=img_filename,
                    data=img['data'],
                    metadata={"page": img['page'], "ext": img['ext']}
                )
                image_metadata.append({
                    "page": img['page'],
                    "path": f"artifacts/{doc_id}/{img_filename}",  # Logical path
                    "ext": img['ext']
                })
            except Exception as e:
                logger.error(f"Failed to save image {img_filename}: {e}")
        
        extracted_payload["images"] = image_metadata

    store.save_document(
        doc_id=doc_id,
        parsed=parsed,
        extracted=extracted_payload,
        embeddings=embeddings,
        chunks=chunks
    )
    logger.info("Ingested doc_id=%s pages=%s chunks=%s images=%s", doc_id, parsed.page_count, len(chunks), len(parsed.images))


    return {
        "doc_id": doc_id,
        "page_count": parsed.page_count,
        "title": parsed.title,
        "author": parsed.author,
    }
