from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from pydantic import BaseModel

from config.settings import Settings, get_settings
from src.extraction.content_extractor import extract_content
from src.functions.arxiv import search_arxiv
from src.ingestion.pdf_parser import PDFParserError, ParsedPDF, parse_pdf
from src.llm.gemini_client import GeminiClient, GeminiClientError, build_gemini_client

from src.storage.document_store import LocalDocumentStore


logger = logging.getLogger(__name__)

MAX_MB = 1024 * 1024
ALLOWED_CONTENT_TYPE = "application/pdf"
ALLOWED_EXTENSION = ".pdf"


ARXIV_TOOL_SCHEMA = {
    "name": "search_arxiv",
    "description": "Search arXiv for papers by natural language description or topic.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query for arXiv papers.",
            }
        },
        "required": ["query"],
    },
}



def get_app_settings() -> Settings:
    return get_settings()


def get_gemini_client(request: Request) -> GeminiClient:
    return request.app.state.gemini_client


def get_document_store(settings: Settings = Depends(get_app_settings)) -> LocalDocumentStore:
    return LocalDocumentStore(settings.storage_path)


class QueryRequest(BaseModel):
    query: str
    doc_id: str | None = None


CONTEXT_CHAR_LIMIT = 12000


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting up Document Q&A Agent")
    settings = get_settings()
    settings.ensure_directories()

    app.state.gemini_client = build_gemini_client()
    logger.info("Gemini client initialized with model %s", settings.gemini_model)

    try:
        yield
    finally:
        client: GeminiClient = app.state.gemini_client  # type: ignore[assignment]
        await client.aclose()
        logger.info("Gemini client closed")


app = FastAPI(lifespan=lifespan, title="Document Q&A Agent", version="0.1.0")


@app.get("/health", tags=["system"])
async def health(settings: Settings = Depends(get_app_settings)) -> dict[str, str | int]:
    return {
        "status": "ok",
        "model": settings.gemini_model,
        "max_tokens": settings.max_tokens,
    }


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


@app.post("/ingest", tags=["documents"])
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


def _build_query_context(store: LocalDocumentStore, query: str, doc_id: str | None) -> str:
    if doc_id:
        doc = store.get(doc_id)
        if not doc:
            return ""
        text = doc.get("full_text") or ""
        return text[:CONTEXT_CHAR_LIMIT] if len(text) > CONTEXT_CHAR_LIMIT else text
    hits = store.search(query, limit=5)
    parts: list[str] = []
    total = 0
    for h in hits:
        doc = store.get(h.doc_id)
        if not doc:
            continue
        title = doc.get("title") or h.doc_id
        text = (doc.get("full_text") or "")[:6000]
        block = f"[{title}]\n{text}"
        if total + len(block) > CONTEXT_CHAR_LIMIT:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


@app.post("/query", tags=["documents"])
async def query(
    body: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    store: LocalDocumentStore = Depends(get_document_store),
    client: GeminiClient = Depends(get_gemini_client),
) -> dict[str, str]:
    q = (body.query or "").strip()
    if not q:
        raise HTTPException(400, "query is required")

    context = _build_query_context(store, q, body.doc_id)
    if not context:
        context = "No relevant local documents found."

    system = (
        "Answer based only on the provided document excerpts. "
        "If the answer is not in the context, say so. Be concise."
    )
    prompt = f"Context:\n{context}\n\nQuestion: {q}"

    try:
        # First call with tools
        response = await client.generate_content(
            prompt,
            system_instruction=system,
            tools=[ARXIV_TOOL_SCHEMA],
        )

        # Handle function call if present
        if response.function_call:
            fc = response.function_call
            if fc.name == "search_arxiv":
                arxiv_query = fc.args.get("query", "")
                logger.info("Executing arXiv search for: %s", arxiv_query)
                
                # Run sync function in threadpool
                results = await run_in_threadpool(search_arxiv, arxiv_query, max_results=3)
                
                if results:
                    arxiv_text = "\n\n".join(
                        f"Title: {r.title}\nAuthors: {', '.join(r.authors)}\nSummary: {r.summary}\nLink: {r.link}"
                        for r in results
                    )
                    context_update = f"\n\n--- arXiv Search Results ---\n{arxiv_text}"
                else:
                    context_update = "\n\n--- arXiv Search Results ---\nNo papers found on arXiv."
                
                # Second call with updated context
                new_prompt = f"{prompt}{context_update}\n\n(Incorporating arXiv results)"
                response = await client.generate_content(
                    new_prompt,
                    system_instruction=system,
                )

        answer = response.text or "I'm sorry, I couldn't generate an answer."
    except GeminiClientError as e:
        logger.error("Gemini query failed: %s", e)
        raise HTTPException(503, "Query service temporarily unavailable") from e

    return {"answer": answer.strip()}

