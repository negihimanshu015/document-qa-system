from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Any

@dataclass(frozen=True, slots=True)
class DocSummary:
    doc_id: str
    title: str | None
    author: str | None
    page_count: int

@dataclass(frozen=True, slots=True)
class SearchHit:
    doc_id: str
    snippet: str
    title: str | None

class DocumentStoreError(RuntimeError):
    """Raised when a store operation fails."""

class DocumentStore(Protocol):
    def save(self, doc_id: str, data: dict[str, Any]) -> None:
        ...

    def get(self, doc_id: str) -> dict[str, Any] | None:
        ...

    def list_docs(self) -> list[DocSummary]:
        ...

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        ...
