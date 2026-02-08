import logging
from typing import Any

import pymongo
from pymongo.errors import PyMongoError

from .base import DocumentStoreError, DocSummary, SearchHit

logger = logging.getLogger(__name__)

class MongoDocumentStore:
    """MongoDB-backed document store."""

    def __init__(self, uri: str, db_name: str, collection_name: str = "documents") -> None:
        self._client = pymongo.MongoClient(uri)
        self._db = self._client[db_name]
        self._collection = self._db[collection_name]
        
        self._collection.create_index("doc_id", unique=True)

    def save(self, doc_id: str, data: dict[str, Any]) -> None:
        try:
            self._collection.replace_one({"doc_id": doc_id}, data, upsert=True)
        except PyMongoError as e:
            logger.error("Failed to save doc %s to Mongo: %s", doc_id, e)
            raise DocumentStoreError(f"Mongo save failed: {e}") from e

    def get(self, doc_id: str) -> dict[str, Any] | None:
        try:
            return self._collection.find_one({"doc_id": doc_id}, {"_id": 0})
        except PyMongoError as e:
            logger.error("Failed to read doc %s from Mongo: %s", doc_id, e)
            raise DocumentStoreError(f"Mongo read failed: {e}") from e

    def list_docs(self) -> list[DocSummary]:
        try:
            cursor = self._collection.find({}, {"doc_id": 1, "title": 1, "author": 1, "page_count": 1, "_id": 0})
            return [
                DocSummary(
                    doc_id=doc.get("doc_id"),
                    title=doc.get("title"),
                    author=doc.get("author"),
                    page_count=doc.get("page_count", 0),
                )
                for doc in cursor
            ]
        except PyMongoError as e:
            logger.error("Failed to list docs from Mongo: %s", e)
            raise DocumentStoreError(f"Mongo list failed: {e}") from e

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        if not query or not query.strip():
            return []
        
        # Using regex for case-insensitive substring search to match LocalDocumentStore behavior        
        regex_query = {"$regex": query, "$options": "i"}
        try:
            cursor = self._collection.find(
                {
                    "$or": [
                        {"full_text": regex_query},
                        {"title": regex_query}
                    ]
                },
                {"doc_id": 1, "title": 1, "full_text": 1, "_id": 0}
            ).limit(limit)

            hits = []
            snippet_len = 200
            q_lower = query.lower()

            for doc in cursor:
                full_text = doc.get("full_text", "")
                idx = full_text.lower().find(q_lower)
                if idx == -1:                    
                    start = 0
                else:
                    start = max(0, idx - snippet_len // 2)
                
                end = min(len(full_text), start + snippet_len)
                snippet = full_text[start:end]
                
                if start > 0:
                    snippet = "…" + snippet
                if end < len(full_text):
                    snippet = snippet + "…"
                
                hits.append(SearchHit(
                    doc_id=doc.get("doc_id"),
                    snippet=snippet.strip(),
                    title=doc.get("title")
                ))
            return hits
        except PyMongoError as e:
            logger.error("Failed to search docs in Mongo: %s", e)
            raise DocumentStoreError(f"Mongo search failed: {e}") from e
