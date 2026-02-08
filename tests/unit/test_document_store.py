
import json
import pytest
from pathlib import Path

from src.storage.local import LocalDocumentStore
from src.storage.base import DocSummary, SearchHit


@pytest.fixture
def doc_store(temp_dir: Path) -> LocalDocumentStore:
    store = LocalDocumentStore(temp_dir)
    return store


def test_list_docs_empty(doc_store: LocalDocumentStore):
    """Test standard list_docs on an empty store."""
    assert doc_store.list_docs() == []


def test_get_nonexistent(doc_store: LocalDocumentStore):
    """Test get returns None for missing documents."""
    assert doc_store.get("missing-id") is None


def test_save_and_get(doc_store: LocalDocumentStore, temp_dir: Path):
    """Test saving a document (manually via file) and retrieving it."""
    doc_id = "test-doc-1"
    payload = {
        "doc_id": doc_id,
        "title": "Test Document",
        "author": "Test Author",
        "full_text": "This is a test document with some content.",
        "page_count": 5
    }
    
    # Simulate ingestion by writing the file directly as the store expects
    file_path = temp_dir / f"{doc_id}.json"
    file_path.write_text(json.dumps(payload), encoding="utf-8")
    
    # Retrieve
    retrieved = doc_store.get(doc_id)
    assert retrieved is not None
    assert retrieved["doc_id"] == doc_id
    assert retrieved["title"] == "Test Document"


def test_list_docs_populated(doc_store: LocalDocumentStore, temp_dir: Path):
    """Test list_docs with existing files."""
    for i in range(3):
        doc_id = f"doc-{i}"
        payload = {
            "doc_id": doc_id,
            "title": f"Title {i}",
            "page_count": 1
        }
        (temp_dir / f"{doc_id}.json").write_text(json.dumps(payload), encoding="utf-8")
        
    docs = doc_store.list_docs()
    assert len(docs) == 3
    # Check that they are DocSummary objects
    assert all(isinstance(d, DocSummary) for d in docs)
    ids = {d.doc_id for d in docs}
    assert ids == {"doc-0", "doc-1", "doc-2"}


def test_search(doc_store: LocalDocumentStore, temp_dir: Path):
    """Test simple text search."""
    doc_id = "search-doc"
    text = "The quick brown fox jumps over the lazy dog."
    payload = {
        "doc_id": doc_id,
        "title": "Search Test",
        "full_text": text
    }
    (temp_dir / f"{doc_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    
    # Match
    hits = doc_store.search("fox")
    assert len(hits) == 1
    assert hits[0].doc_id == doc_id
    assert "fox" in hits[0].snippet.lower()
    
    # No match
    hits = doc_store.search("invalid_term")
    assert len(hits) == 0
