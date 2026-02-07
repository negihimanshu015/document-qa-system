import logging
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from config.settings import Settings
from src.api.dependencies import get_app_settings, get_gemini_client, get_document_store
from src.llm.gemini_client import GeminiClient, GeminiClientError
from src.storage.document_store import LocalDocumentStore

logger = logging.getLogger(__name__)

router = APIRouter()

CONTEXT_CHAR_LIMIT = 12000


class QueryRequest(BaseModel):
    query: str
    doc_id: str | None = None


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


@router.post("/query", tags=["documents"])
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
        response = await client.generate_content(
            prompt,
            system_instruction=system,
        )
        answer = response.text or "I'm sorry, I couldn't generate an answer."
    except GeminiClientError as e:
        logger.error("Gemini query failed: %s", e)
        raise HTTPException(503, "Query service temporarily unavailable") from e

    return {"answer": answer.strip()}
