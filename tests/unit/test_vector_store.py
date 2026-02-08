
import pytest
import numpy as np
from pathlib import Path
from src.storage.vector_store import VectorStore

def test_vector_store_add_and_search(temp_storage_path: Path):
    store = VectorStore(temp_storage_path / "vec_store")
    
    vectors = [[0.1, 0.2], [0.3, 0.4]]
    metadatas = [{"id": 1}, {"id": 2}]
    
    store.add(vectors, metadatas)
    
    # Reload to test persistence
    store2 = VectorStore(temp_storage_path / "vec_store")
    assert len(store2._metadata) == 2
    
    # Search
    query = [0.1, 0.2]
    results = store2.search(query, k=1)
    assert len(results) == 1
    assert results[0].metadata["id"] == 1
    assert results[0].score < 0.0001 # Should be near 0 distance

def test_vector_store_persistence(temp_storage_path: Path):
    store = VectorStore(temp_storage_path / "vec_store_persist")
    vectors = [[1.0, 0.0]]
    metadatas = [{"doc": "test"}]
    store.add(vectors, metadatas)
    
    # Check files exist
    assert (temp_storage_path / "vec_store_persist" / "index.faiss").exists()
    assert (temp_storage_path / "vec_store_persist" / "metadata.pkl").exists() 
