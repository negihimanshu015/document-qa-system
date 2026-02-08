from fastapi import Depends, Request, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from config.settings import Settings, get_settings
from src.llm.gemini_client import GeminiClient
from src.storage.base import DocumentStore
from src.storage.local import LocalDocumentStore
from src.storage.mongo import MongoDocumentStore
from src.storage.hybrid import HybridDocumentStore
from src.llm.embedding import EmbeddingModel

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


def get_embedding_model(request: Request) -> EmbeddingModel:
    return request.app.state.embedding_model


def get_document_store(settings: Settings = Depends(get_app_settings)) -> DocumentStore:
    local_store = LocalDocumentStore(settings.storage_path)

    if settings.storage_type.lower() == "mongodb":
        if not settings.mongo_uri or not settings.mongo_database:
            raise RuntimeError("MONGODB_URI and MONGODB_DB_NAME must be set when STORAGE_TYPE is mongodb")
        
        mongo_store = MongoDocumentStore(settings.mongo_uri, settings.mongo_database)
        return HybridDocumentStore(primary=mongo_store, secondary=local_store)
    
    return local_store
