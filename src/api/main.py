from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI

from config.settings import Settings, get_settings
from src.api.dependencies import get_app_settings, get_api_key
from src.api.ratelimit import check_rate_limit
from src.api.routers import arxiv, ingest, query
from src.llm.gemini_client import GeminiClient, build_gemini_client
from src.utils.logging import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    logger.info("Starting up Document Q&A Agent")
    settings = get_settings()
    logger.info("Storage Type: %s", settings.storage_type)
    settings.ensure_directories()

    app.state.gemini_client = build_gemini_client()
    logger.info("Gemini client initialized with model %s", settings.gemini_model)

    from src.llm.embedding import EmbeddingModel
    app.state.embedding_model = EmbeddingModel()
    logger.info("Embedding model initialized")

    try:
        yield
    finally:
        client: GeminiClient = app.state.gemini_client  # type: ignore[assignment]
        await client.aclose()
        logger.info("Gemini client closed")


app = FastAPI(lifespan=lifespan, title="Document Q&A Agent", version="0.1.0")

app.include_router(ingest.router, dependencies=[Depends(get_api_key), Depends(check_rate_limit)])
app.include_router(query.router, dependencies=[Depends(get_api_key), Depends(check_rate_limit)])
app.include_router(arxiv.router, dependencies=[Depends(get_api_key), Depends(check_rate_limit)])


@app.get("/health", tags=["system"])
async def health(settings: Settings = Depends(get_app_settings)) -> dict[str, str | int]:
    return {
        "status": "ok",
        "model": settings.gemini_model,
        "max_tokens": settings.max_tokens,
    }
