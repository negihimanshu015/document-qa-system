"""Embedding service using Sentence Transformers."""
from __future__ import annotations

import logging
from typing import List

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class EmbeddingModel:
    """
    Wrapper for Sentence Transformer models to generate text embeddings.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            self._model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model {model_name}: {e}")
            raise

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text string."""
        if not text:
             return []
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of text strings."""
        if not texts:
            return []
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
