import logging
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from src.api.dependencies import get_gemini_client
from src.functions.arxiv import search_arxiv
from src.llm.gemini_client import GeminiClient, GeminiClientError

logger = logging.getLogger(__name__)

router = APIRouter()


class ArxivRequest(BaseModel):
    query: str


@router.post("/arxiv", tags=["arxiv"])
async def arxiv_query(
    body: ArxivRequest,
    client: GeminiClient = Depends(get_gemini_client),
) -> dict[str, str]:
    q = (body.query or "").strip()
    if not q:
        raise HTTPException(400, "query is required")

    logger.info("Executing arXiv search for: %s", q)
    
    # Run sync function in threadpool
    results = await run_in_threadpool(search_arxiv, q, max_results=5)
    
    if results:
        arxiv_text = "\n\n".join(
            f"Title: {r.title}\nAuthors: {', '.join(r.authors)}\nSummary: {r.summary}\nLink: {r.link}"
            for r in results
        )
        context = f"--- arXiv Search Results ---\n{arxiv_text}"
    else:
        context = "No papers found on arXiv."

    system = (
        "Answer based on the provided arXiv paper summaries. "
        "Provide a comprehensive answer citing the papers where relevant. "
        "If no relevant information is found, say so."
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
