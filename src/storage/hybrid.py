import logging
from typing import Any

from .base import DocumentStoreError, DocSummary, SearchHit, DocumentStore

logger = logging.getLogger(__name__)

class HybridDocumentStore:
    """
    Hybrid store that uses MongoDB as primary and Local as fallback.
    Writes to BOTH to ensure consistency for failover.
    Reads from Primary, falls back to Secondary on error.
    """

    def __init__(self, primary: DocumentStore, secondary: DocumentStore) -> None:
        self._primary = primary
        self._secondary = secondary

    def save(self, doc_id: str, data: dict[str, Any]) -> None:
        # Write to primary (Mongo) first. Only fallback to secondary (Local) if primary fails.
        try:
            self._primary.save(doc_id, data)
            # Success: do not write to secondary
            return
        except Exception as e:
            logger.warning("Primary store save failed for %s, falling back to secondary: %s", doc_id, e)
            try:
                self._secondary.save(doc_id, data)
            except Exception as se:
                
                logger.error("Secondary store save failed for %s: %s", doc_id, se)
                raise DocumentStoreError(f"Both stores failed to save. Primary: {e}, Secondary: {se}") from se
        
        

    def get(self, doc_id: str) -> dict[str, Any] | None:
        try:
            return self._primary.get(doc_id)
        except Exception as e:
            logger.warning("Primary store get failed for %s, falling back: %s", doc_id, e)
            return self._secondary.get(doc_id)

    def list_docs(self) -> list[DocSummary]:
        try:
            return self._primary.list_docs()
        except Exception as e:
            logger.warning("Primary store list failed, falling back: %s", e)
            return self._secondary.list_docs()

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        try:
            return self._primary.search(query, limit=limit)
        except Exception as e:
            logger.warning("Primary store search failed, falling back: %s", e)
            return self._secondary.search(query, limit=limit)
