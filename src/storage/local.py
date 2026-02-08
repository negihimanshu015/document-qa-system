import json
import logging
from pathlib import Path
from typing import Any

from .base import DocumentStoreError, DocSummary, SearchHit

logger = logging.getLogger(__name__)

class LocalDocumentStore:
    """
    Filesystem-backed store that reads JSON files produced by the ingest route.
    Supports get-by-id, list, and simple text search over full_text.
    """

    def __init__(self, storage_path: Path) -> None:
        self._root = Path(storage_path)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, doc_id: str, data: dict[str, Any]) -> None:
        path = self._root / f"{doc_id}.json"
        try:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            logger.error("Failed to save doc %s locally: %s", doc_id, e)
            raise DocumentStoreError(f"Local save failed: {e}") from e

    def get(self, doc_id: str) -> dict[str, Any] | None:
        """Return full document payload (doc_id, title, author, subject, page_count, full_text, page_texts) or None."""
        path = self._root / f"{doc_id}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Failed to read doc %s: %s", doc_id, e)
            return None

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
                # Search in full_text OR title
                text_to_search = (full_text + " " + (title or "")).lower()
                if q not in text_to_search:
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
