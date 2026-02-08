from fastapi import Depends, Request
from config.settings import Settings, get_settings
from src.llm.gemini_client import GeminiClient
from src.storage import DocumentStore, LocalDocumentStore, MongoDocumentStore, HybridDocumentStore


def get_app_settings() -> Settings:
    return get_settings()


def get_gemini_client(request: Request) -> GeminiClient:
    return request.app.state.gemini_client


def get_document_store(settings: Settings = Depends(get_app_settings)) -> DocumentStore:
    local_store = LocalDocumentStore(settings.storage_path)
    
    if settings.mongodb_uri:
        mongo_store = MongoDocumentStore(settings.mongodb_uri, settings.mongodb_db_name)
        return HybridDocumentStore(primary=mongo_store, secondary=local_store)
    
    return local_store
