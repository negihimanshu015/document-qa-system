from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Protocol, runtime_checkable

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

@runtime_checkable
class DocumentStore(Protocol):
    """Interface for document storage backends."""

    def get(self, doc_id: str) -> dict | None:
        ...

    def save_document(
        self,
        doc_id: str,
        parsed: Any,
        extracted: dict,
        embeddings: List[List[float]],
        chunks: List[str],
    ) -> None:
        ...

    def list_docs(self) -> list[DocSummary]:
        ...

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        ...

    def search_semantic(self, query_projection: List[float], k: int = 5) -> list[SearchHit]:
        ...

    def save_artifact(self, doc_id: str, artifact_name: str, data: bytes, metadata: dict | None = None) -> None:
        """Save a binary artifact (e.g. image) associated with a document."""
        ...

    def get_artifact(self, doc_id: str, artifact_name: str) -> bytes | None:
        """Retrieve a binary artifact."""
        ...
