from fastapi import Depends, Request, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from config.settings import Settings, get_settings
from src.llm.gemini_client import GeminiClient
from src.storage.document_store import DocumentStore, LocalDocumentStore
from src.storage.mongo import MongoDocumentStore

_api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

def get_app_settings() -> Settings:
    return get_settings()


async def get_api_key(
    api_key_header: str = Security(_api_key_header),
    settings: Settings = Depends(get_app_settings),
) -> str | None:
    if settings.app_api_key:
        if not api_key_header:
             raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing API Key",
            )
        if api_key_header != settings.app_api_key:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid API Key",
            )
    return api_key_header



def get_gemini_client(request: Request) -> GeminiClient:
    return request.app.state.gemini_client


def get_embedding_model(request: Request) -> "EmbeddingModel":  # type: ignore
    return request.app.state.embedding_model


def get_document_store(settings: Settings = Depends(get_app_settings)) -> DocumentStore:
    if settings.storage_type.lower() == "mongodb":
        if not settings.mongo_uri or not settings.mongo_database:
             raise RuntimeError("MONGO_URI and MONGO_DATABASE must be set when STORAGE_TYPE is mongodb")
        return MongoDocumentStore(settings.mongo_uri, settings.mongo_database)
    
    return LocalDocumentStore(settings.storage_path)
