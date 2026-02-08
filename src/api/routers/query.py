import logging
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from config.settings import Settings

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from config.settings import Settings
from src.api.dependencies import get_app_settings, get_gemini_client, get_document_store, get_embedding_model
from src.llm.gemini_client import GeminiClient, GeminiClientError
from src.storage.document_store import DocumentStore
from src.llm.embedding import EmbeddingModel

logger = logging.getLogger(__name__)

router = APIRouter()

CONTEXT_CHAR_LIMIT = 12000


class QueryRequest(BaseModel):
    query: str
    doc_id: str | None = None


def _build_query_context(
    store: DocumentStore, 
    query: str, 
    doc_id: str | None,
    embedding_model: EmbeddingModel
) -> str:
    if doc_id:
        doc = store.get(doc_id)
        if not doc:
            return ""
        text = doc.get("full_text") or ""
        return text[:CONTEXT_CHAR_LIMIT] if len(text) > CONTEXT_CHAR_LIMIT else text
    
    # Semantic Search
    query_vec = embedding_model.embed(query)
    hits = store.search_semantic(query_vec, k=5)
    
    parts: list[str] = []
    total = 0
    for h in hits:
        # h.snippet is the chunk text
        block = f"[{h.title or 'Unknown'}]\n{h.snippet}"
        if total + len(block) > CONTEXT_CHAR_LIMIT:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


@router.post("/query", tags=["documents"])
async def query(
    body: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    store: DocumentStore = Depends(get_document_store),
    client: GeminiClient = Depends(get_gemini_client),
    embedding_model: EmbeddingModel = Depends(get_embedding_model),
) -> dict[str, str]:
    q = (body.query or "").strip()
    if not q:
        raise HTTPException(400, "query is required")

    context = _build_query_context(store, q, body.doc_id, embedding_model)
    if not context:
        context = "No relevant documents found."

    system = (
        "Answer based on the provided context (documents) or by using tools. "
        "If the answer is not in the context, check the tools. "
        "Be concise."
    )
    
    # Initial user message
    messages = [
        {"role": "user", "parts": [{"text": f"Context:\n{context}\n\nQuestion: {q}"}]}
    ]

    from src.functions.registry import TOOLS_DEF, execute_tool

    try:
        # First turn
        response = await client.generate_content(
            contents=messages,
            system_instruction=system,
            tools=TOOLS_DEF
        )

        # Tool execution loop (limit 3 turns)
        for _ in range(3):
            if response.function_call:
                fc = response.function_call
                
                # Append model's function call to history
                messages.append({
                    "role": "model", 
                    "parts": [{
                        "functionCall": {
                            "name": fc.name,
                            "args": fc.args
                        }
                    }]
                })
                
                # Execute tool
                result_json = await execute_tool(fc.name, fc.args)
                
                # Append tool response
                messages.append({
                    "role": "function",
                    "parts": [{
                        "functionResponse": {
                            "name": fc.name,
                            "response": {"name": fc.name, "content": result_json} 
                        }
                    }]
                })

                # Next turn
                response = await client.generate_content(
                    contents=messages,
                    system_instruction=system,
                    tools=TOOLS_DEF
                )
            elif response.text:
                answer = response.text
                break
            else:
                answer = "I'm sorry, I couldn't generate an answer."
                break
        else:
             answer = response.text or "I'm sorry, I couldn't generate an answer (max turns reached)."

    except GeminiClientError as e:
        logger.error("Gemini query failed: %s", e)
        raise HTTPException(503, "Query service temporarily unavailable") from e

    return {"answer": answer.strip()}
