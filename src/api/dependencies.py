from fastapi import Depends, Request
from config.settings import Settings, get_settings
from src.llm.gemini_client import GeminiClient
from src.storage.document_store import LocalDocumentStore

def get_app_settings() -> Settings:
    return get_settings()


def get_gemini_client(request: Request) -> GeminiClient:
    return request.app.state.gemini_client


def get_document_store(settings: Settings = Depends(get_app_settings)) -> LocalDocumentStore:
    return LocalDocumentStore(settings.storage_path)
