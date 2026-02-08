import logging
from typing import Any, List

from src.storage.base import DocumentStoreError, DocSummary, SearchHit, DocumentStore

logger = logging.getLogger(__name__)

class HybridDocumentStore:
    """
    Hybrid store that uses MongoDB as primary and Local as fallback.
    Writes to BOTH to ensure consistency for failover (or at least tries to).
    Reads from Primary, falls back to Secondary on error.
    """

    def __init__(self, primary: DocumentStore, secondary: DocumentStore) -> None:
        self._primary = primary
        self._secondary = secondary

    def get(self, doc_id: str) -> dict[str, Any] | None:
        try:
            return self._primary.get(doc_id)
        except Exception as e:
            logger.warning("Primary store get failed for %s, falling back: %s", doc_id, e)
            return self._secondary.get(doc_id)

    def save_document(
        self,
        doc_id: str,
        parsed: Any,
        extracted: dict,
        embeddings: List[List[float]],
        chunks: List[str],
    ) -> None:
        # Write to primary (Mongo) first.
        try:
            self._primary.save_document(doc_id, parsed, extracted, embeddings, chunks)
        except Exception as e:
            logger.warning("Primary store save failed for %s, falling back to secondary: %s", doc_id, e)
            try:
                self._secondary.save_document(doc_id, parsed, extracted, embeddings, chunks)
            except Exception as se:
                logger.error("Secondary store save failed for %s: %s", doc_id, se)
                raise DocumentStoreError(f"Both stores failed to save. Primary: {e}, Secondary: {se}") from se
            return

        # Optional: Write to secondary as well for sync?
        # For now, let's keep it simple and just write to primary if it works.
        # But if we want it to be a true "Hybrid" where we can switch back and forth, 
        # we should probably write to both.
        # Let's write to both.
        try:
            self._secondary.save_document(doc_id, parsed, extracted, embeddings, chunks)
        except Exception as e:
             logger.warning("Secondary store sync failed for %s (non-fatal): %s", doc_id, e)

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

    def search_semantic(self, query_projection: List[float], k: int = 5) -> list[SearchHit]:
        try:
            return self._primary.search_semantic(query_projection, k=k)
        except Exception as e:
            logger.warning("Primary store semantic search failed, falling back: %s", e)
            return self._secondary.search_semantic(query_projection, k=k)

    def save_artifact(self, doc_id: str, artifact_name: str, data: bytes, metadata: dict | None = None) -> None:
        try:
            self._primary.save_artifact(doc_id, artifact_name, data, metadata)
        except Exception as e:
            logger.warning("Primary store artifact save failed, falling back: %s", e)
            # Try secondary
            try:
                self._secondary.save_artifact(doc_id, artifact_name, data, metadata)
                return
            except Exception as se:
                raise DocumentStoreError(f"Both stores failed to save artifact. Primary: {e}, Secondary: {se}") from se
        
        # Sync secondary
        try:
            self._secondary.save_artifact(doc_id, artifact_name, data, metadata)
        except Exception as e:
            logger.warning("Secondary store artifact sync failed (non-fatal): %s", e)

    def get_artifact(self, doc_id: str, artifact_name: str) -> bytes | None:
        try:
            return self._primary.get_artifact(doc_id, artifact_name)
        except Exception as e:
             logger.warning("Primary store artifact get failed, falling back: %s", e)
             return self._secondary.get_artifact(doc_id, artifact_name)
