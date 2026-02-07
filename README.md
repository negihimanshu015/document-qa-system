# Document-Q-A-

## Storage Strategy

Documents are stored locally as persistent JSON files.

- **Strategy**: Filesystem-backed document store.
- **Format**: Each document is saved as a single JSON file (e.g., `{doc_id}.json`).
- **Location**: Configurable via `STORAGE_PATH` in `.env` (default: `./data` or similar).
- **Schema**:
  - `doc_id`: UUIDv4
  - `metadata`: `title`, `author`, `page_count`
  - `content`: `full_text` (raw text), `page_texts` (per-page list)
  - `structure`: `sections` (headings + content), `tables` (extracted data), `references`
- **Retrieval**: Direct file read by ID or linear scan for search.