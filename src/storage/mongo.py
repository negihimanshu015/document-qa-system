"""MongoDB-backed document and vector storage."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict
from typing import Any, List, Optional

import gridfs
import pymongo
from pymongo.collection import Collection
from pymongo.database import Database

from src.storage.document_store import DocSummary, DocumentStore, SearchHit
from src.storage.vector_store import VectorStore, VectorSearchResult

logger = logging.getLogger(__name__)


class MongoVectorStore:
    """
    MongoDB-backed vector store.
    Stores vectors in a MongoDB collection but loads them into FAISS for search.
    """

    def __init__(self, db: Database, collection_name: str = "vectors") -> None:
        self._collection: Collection = db[collection_name]
        # We reuse the local VectorStore logic for the in-memory index
        # But we need to initialize it without a file path since we load from Mongo
        # A bit of a hack: we'll use a temporary in-memory FAISS index wrapper
        # or just reuse the logic. Let's reuse the logic by creating a dummy path
        # or better, instantiating a VectorStore and manually populating it.
        # Actually, VectorStore takes a path. Let's just use a transient one or internal logic.
        # For simplicity, let's just use faiss directly here to avoid file dependencies.
        import faiss
        import numpy as np
        
        self._index: Optional[faiss.Index] = None
        self._metadata: List[dict] = []
        
        self._load_from_mongo()

    def _load_from_mongo(self) -> None:
        """Load all vectors from MongoDB into memory."""
        cursor = self._collection.find({})
        vectors = []
        metadatas = []
        
        for doc in cursor:
            vectors.append(doc["vector"])
            # Remove mongo-specific fields
            meta = {k: v for k, v in doc.items() if k not in ("_id", "vector")}
            metadatas.append(meta)

        if not vectors:
            logger.info("Initialized empty Mongo vector store")
            return

        import numpy as np
        import faiss

        dim = len(vectors[0])
        np_vectors = np.array(vectors, dtype=np.float32)
        
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(np_vectors)
        self._metadata = metadatas
        
        logger.info(f"Loaded {len(vectors)} vectors from MongoDB")

    def add(self, vectors: List[List[float]], metadatas: List[dict]) -> None:
        """Add vectors to MongoDB and update local index."""
        if not vectors:
            return

        import numpy as np
        import faiss

        # 1. Update MongoDB
        docs = []
        for vec, meta in zip(vectors, metadatas):
            doc = meta.copy()
            doc["vector"] = vec
            docs.append(doc)
        
        if docs:
            self._collection.insert_many(docs)

        # 2. Update local index
        dim = len(vectors[0])
        np_vectors = np.array(vectors, dtype=np.float32)

        if self._index is None:
            self._index = faiss.IndexFlatL2(dim)
        
        # Check dim
        if self._index.d != dim:
             # This might happen if DB uses different dim. 
             # For now, assume consistent dim.
             logger.error(f"Dimension mismatch: index {self._index.d} vs new {dim}")
             return

        self._index.add(np_vectors)
        self._metadata.extend(metadatas)
        
        logger.info(f"Added {len(vectors)} vectors to Mongo store")

    def search(self, query_vector: List[float], k: int = 5) -> List[VectorSearchResult]:
        if self._index is None or self._index.ntotal == 0:
            return []

        import numpy as np
        np_query = np.array([query_vector], dtype=np.float32)
        distances, indices = self._index.search(np_query, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            
            meta = self._metadata[idx]
            results.append(VectorSearchResult(
                doc_id=meta.get("doc_id", "unknown"),
                score=float(dist),
                metadata=meta
            ))
            
        return results


class MongoDocumentStore:
    """MongoDB-backed document store."""

    def __init__(self, uri: str, database: str) -> None:
        self._client = pymongo.MongoClient(uri)
        self._db = self._client[database]
        self._collection = self._db["documents"]
        self._fs = gridfs.GridFS(self._db)
        
        # Initialize vector store
        self._vector_store = MongoVectorStore(self._db)

    def get(self, doc_id: str) -> dict | None:
        doc = self._collection.find_one({"doc_id": doc_id})
        if doc:
            # Remove _id
            doc.pop("_id", None)
        return doc

    def save_document(
        self,
        doc_id: str,
        parsed: Any,  # ParsedPDF
        extracted: dict,
        embeddings: List[List[float]],
        chunks: List[str],
    ) -> None:
        # 1. Save Document JSON
        payload = {
            "doc_id": doc_id,
            "title": parsed.title,
            "author": parsed.author,
            "subject": parsed.subject,
            "page_count": parsed.page_count,
            "full_text": parsed.full_text,
            "page_texts": list(parsed.page_texts),
            "abstract": extracted.get("abstract"),
            "sections": extracted.get("sections", []),
            "tables": extracted.get("tables", []),
            "references": extracted.get("references", []),
            # Images metadata is already in 'extracted' if processed
        }
        
        self._collection.replace_one(
            {"doc_id": doc_id}, 
            payload, 
            upsert=True
        )

        # 2. Add to VectorStore
        metadatas = []
        for i, (emb, chunk) in enumerate(zip(embeddings, chunks)):
             metadatas.append({
                 "doc_id": doc_id,
                 "chunk_index": i,
                 "text": chunk,
                 "title": parsed.title
             })
        
        self._vector_store.add(embeddings, metadatas)
        logger.info(f"Saved doc {doc_id} to MongoDB")

    def list_docs(self) -> list[DocSummary]:
        cursor = self._collection.find({}, {"doc_id": 1, "title": 1, "author": 1, "page_count": 1})
        out = []
        for doc in cursor:
            out.append(DocSummary(
                doc_id=doc.get("doc_id"),
                title=doc.get("title"),
                author=doc.get("author"),
                page_count=doc.get("page_count", 0)
            ))
        return out

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        """
        Simple text search using regex (substring match equivalent to local store).
        For better performance, use Atlas Search or Text Indexes.
        """
        if not query or not query.strip():
            return []
        
        q = query.strip()
        # Case-insensitive regex
        regex = re.compile(re.escape(q), re.IGNORECASE)
        
        cursor = self._collection.find(
            {"full_text": regex},
            {"doc_id": 1, "title": 1, "full_text": 1}
        ).limit(limit)

        snippet_len = 200
        hits = []
        
        for doc in cursor:
            full_text = doc.get("full_text", "")
            # Find snippet
            match = regex.search(full_text)
            if match:
                start = max(0, match.start() - snippet_len // 2)
                end = min(len(full_text), start + snippet_len)
                snippet = full_text[start:end]
                if start > 0: snippet = "…" + snippet
                if end < len(full_text): snippet = snippet + "…"
            else:
                snippet = full_text[:snippet_len]

            hits.append(SearchHit(
                doc_id=doc["doc_id"],
                snippet=snippet.strip(),
                title=doc.get("title")
            ))
            
        return hits

    def search_semantic(self, query_projection: List[float], k: int = 5) -> list[SearchHit]:
        results = self._vector_store.search(query_projection, k)
        hits = []
        for r in results:
            hits.append(SearchHit(
                doc_id=r.doc_id,
                snippet=r.metadata.get("text", ""),
                title=r.metadata.get("title")
            ))
        return hits

    def save_artifact(self, doc_id: str, artifact_name: str, data: bytes, metadata: dict | None = None) -> None:
        """Save artifact to GridFS."""
        filename = f"{doc_id}/{artifact_name}"
        # Check if exists and delete
        existing = self._fs.find_one({"filename": filename})
        if existing:
            self._fs.delete(existing._id)
            
        meta = metadata or {}
        meta["doc_id"] = doc_id
        meta["artifact_name"] = artifact_name
        
        self._fs.put(
            data, 
            filename=filename, 
            metadata=meta
        )
        logger.debug(f"Saved artifact {filename} to GridFS")

    def get_artifact(self, doc_id: str, artifact_name: str) -> bytes | None:
        """Retrieve artifact from GridFS."""
        filename = f"{doc_id}/{artifact_name}"
        try:
            grid_out = self._fs.find_one({"filename": filename})
            if grid_out:
                return grid_out.read()
            return None
        except Exception as e:
            logger.error(f"Error reading artifact {filename}: {e}")
            return None
