"""Document storage and retrieval for ingested PDFs."""


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import logging
from typing import Any, List, Optional, Protocol, runtime_checkable

from src.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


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


class DocumentStoreError(RuntimeError):
    """Raised when a store operation fails."""


class LocalDocumentStore:
    """
    Filesystem-backed store that reads JSON files produced by the ingest route.
    Supports get-by-id, list, and simple text search over full_text.
    """

    def __init__(self, storage_path: Path) -> None:
        self._root = Path(storage_path)
        # Initialize VectorStore in the same directory
        self._vector_store = VectorStore(self._root / "vectors")
        self._artifacts_root = self._root / "artifacts"

    def _ensure_dirs(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        self._artifacts_root.mkdir(parents=True, exist_ok=True)

    def get(self, doc_id: str) -> dict | None:
        """Return full document payload (doc_id, title, author, subject, page_count, full_text, page_texts) or None."""
        # Check if dir exists first to avoid creating it just for a get check?
        # Actually standard get doesn't need to create dirs if they don't exist.
        if not self._root.is_dir():
             return None
        
        path = self._root / f"{doc_id}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Failed to read doc %s: %s", doc_id, e)
            return None

    def save_document(
        self, 
        doc_id: str, 
        parsed: Any,  # ParsedPDF
        extracted: dict, 
        embeddings: List[List[float]],
        chunks: List[str]
    ) -> None:
        """Save document JSON and add embeddings to vector store."""
        self._ensure_dirs()
        
        # 1. Save JSON
        path = self._root / f"{doc_id}.json"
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
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        # 2. Add to VectorStore
        # We need to map each embedding to the doc_id and the specific chunk text
        # For simplicity, we'll store the chunk text in metadata for now, 
        # or just the doc_id and use the text from the JSON (if we can map back).
        # Storing chunk text in metadata is easier for retrieval.
        metadatas = []
        for i, (emb, chunk) in enumerate(zip(embeddings, chunks)):
             metadatas.append({
                 "doc_id": doc_id,
                 "chunk_index": i,
                 "text": chunk,
                 "title": parsed.title
             })
        
        self._vector_store.add(embeddings, metadatas)
        logger.info(f"Saved doc {doc_id} and {len(embeddings)} vectors.")

    def list_docs(self) -> list[DocSummary]:
        """List all stored documents as summaries."""
        out: list[DocSummary] = []
        if not self._root.is_dir():
            return out
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                out.append(
                    DocSummary(
                        doc_id=data.get("doc_id", path.stem),
                        title=data.get("title"),
                        author=data.get("author"),
                        page_count=data.get("page_count", 0),
                    )
                )
            except (OSError, json.JSONDecodeError, KeyError):
                continue
        return out

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        """
        Simple substring search over full_text. Returns matching docs with a short snippet.
        Case-insensitive; snippets are truncated to a reasonable length.
        """
        if not query or not query.strip():
            return []
        q = query.strip().lower()
        snippet_len = 200
        hits: list[SearchHit] = []
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                doc_id = data.get("doc_id", path.stem)
                title = data.get("title")
                full_text = data.get("full_text") or ""
                if q not in full_text.lower():
                    continue
                idx = full_text.lower().find(q)
                start = max(0, idx - snippet_len // 2)
                end = min(len(full_text), start + snippet_len)
                snippet = full_text[start:end]
                if start > 0:
                    snippet = "…" + snippet
                if end < len(full_text):
                    snippet = snippet + "…"
                hits.append(SearchHit(doc_id=doc_id, snippet=snippet.strip(), title=title))
                if len(hits) >= limit:
                    break
            except (OSError, json.JSONDecodeError):
                continue
        return hits

    def search_semantic(self, query_projection: List[float], k: int = 5) -> list[SearchHit]:
        """
        Semantic search using the vector store.
        """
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
        """Save a binary artifact to the filesystem."""
        self._ensure_dirs()
        doc_artifacts_dir = self._artifacts_root / doc_id
        doc_artifacts_dir.mkdir(parents=True, exist_ok=True)
        path = doc_artifacts_dir / artifact_name
        try:
            path.write_bytes(data)
            logger.debug(f"Saved artifact {artifact_name} for doc {doc_id}")
        except OSError as e:
            logger.error(f"Failed to save artifact {artifact_name}: {e}")
            raise DocumentStoreError(f"Failed to save artifact: {e}")

    def get_artifact(self, doc_id: str, artifact_name: str) -> bytes | None:
        """Retrieve a binary artifact from the filesystem."""
        path = self._artifacts_root / doc_id / artifact_name
        if not path.is_file():
            return None
        try:
            return path.read_bytes()
        except OSError as e:
            logger.error(f"Failed to read artifact {artifact_name}: {e}")
            return None
