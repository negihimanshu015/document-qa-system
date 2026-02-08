"""Vector storage using FAISS."""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VectorSearchResult:
    doc_id: str
    score: float
    metadata: Dict[str, Any]


class VectorStore:
    """
    FAISS-based vector store for semantic search.
    Manages the index and a metadata store mapping index IDs to document metadata.
    """

    def __init__(self, index_path: Path) -> None:
        self._index_path = index_path
        self._index_file = index_path / "index.faiss"
        self._metadata_file = index_path / "metadata.pkl"
        
        self._index: Optional[faiss.Index] = None
        self._metadata: List[Dict[str, Any]] = []
        
        self._load()

    def _load(self) -> None:
        if self._index_file.exists() and self._metadata_file.exists():
            try:
                self._index = faiss.read_index(str(self._index_file))
                with open(self._metadata_file, "rb") as f:
                    self._metadata = pickle.load(f)
                logger.info(f"Loaded vector store with {len(self._metadata)} vectors")
            except Exception as e:
                logger.error(f"Failed to load vector store: {e}")
                self._index = None
                self._metadata = []
        else:
            logger.info("Initialized empty vector store")

    def _save(self) -> None:
        self._index_path.mkdir(parents=True, exist_ok=True)
        if self._index:
            faiss.write_index(self._index, str(self._index_file))
        with open(self._metadata_file, "wb") as f:
            pickle.dump(self._metadata, f)

    def add(self, vectors: List[List[float]], metadatas: List[Dict[str, Any]]) -> None:
        """Add vectors and their corresponding metadata to the store."""
        if not vectors:
            return

        dim = len(vectors[0])
        np_vectors = np.array(vectors, dtype=np.float32)

        if self._index is None:
            self._index = faiss.IndexFlatL2(dim)
        
        if self._index.d != dim:
             raise ValueError(f"Vector dimension mismatch: expected {self._index.d}, got {dim}")

        self._index.add(np_vectors)
        self._metadata.extend(metadatas)
        self._save()
        logger.info(f"Added {len(vectors)} vectors to store")

    def search(self, query_vector: List[float], k: int = 5) -> List[VectorSearchResult]:
        """Search for similar vectors."""
        if self._index is None or self._index.ntotal == 0:
            return []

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

    def clear(self) -> None:
        """Clear the vector store."""
        self._index = None
        self._metadata = []
        if self._index_file.exists():
            self._index_file.unlink()
        if self._metadata_file.exists():
            self._metadata_file.unlink()
        logger.info("Cleared vector store")
