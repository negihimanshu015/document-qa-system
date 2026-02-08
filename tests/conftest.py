
import pytest
from unittest.mock import MagicMock, AsyncMock
from pathlib import Path
from typing import Generator
import json

from fastapi.testclient import TestClient

from config.settings import Settings, get_settings
from src.api.main import app
from src.llm.gemini_client import GeminiClient, GeminiResponse
from src.llm.embedding import EmbeddingModel
from src.storage.document_store import LocalDocumentStore

# --- Mocks ---

@pytest.fixture
def mock_embedding_model() -> Generator[MagicMock, None, None]:
    mock = MagicMock(spec=EmbeddingModel)
    # Default mock embedding (dim 384 is common for all-MiniLM-L6-v2, though code uses what it gets)
    mock.embed.return_value = [0.1] * 2
    mock.embed_batch.return_value = [[0.1] * 2] 
    yield mock

@pytest.fixture
def mock_gemini_client() -> Generator[AsyncMock, None, None]:
    mock = AsyncMock(spec=GeminiClient)
    # Mock successful response
    mock.generate_content.return_value = GeminiResponse(text="Test answer", function_call=None)
    mock.aclose = AsyncMock()
    yield mock

# --- Settings & App ---

@pytest.fixture
def temp_storage_path(tmp_path: Path) -> Path:
    return tmp_path

@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Alias for compatibility with existing tests."""
    return tmp_path

@pytest.fixture
def test_settings(temp_storage_path: Path) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        app_api_key="test-app-key", # Auth enabled
        storage_path=temp_storage_path / "documents",
        vector_store_path=temp_storage_path / "vectors",
        max_file_size_mb=10,
        allowed_file_types=("pdf",),
        log_level="DEBUG"
    )

@pytest.fixture
def client(test_settings: Settings, mock_embedding_model: MagicMock, mock_gemini_client: AsyncMock) -> Generator[TestClient, None, None]:
    # Override dependency
    app.dependency_overrides[get_settings] = lambda: test_settings
    
    # Inject mocks into app state
    app.state.embedding_model = mock_embedding_model
    app.state.gemini_client = mock_gemini_client
    
    # Create client
    with TestClient(app) as c:
        # We need to set the API key in headers for all requests if auth is enabled
        c.headers.update({"x-api-key": test_settings.app_api_key})
        yield c

    # Cleanup overrides
    app.dependency_overrides.clear()

# --- Data Fixtures ---

@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a dummy PDF file for testing."""
    # We create a minimal valid PDF or just a file with PDF header if parser is mocked.
    # But since we use real pdfplumber/pypdf, we should try to use a valid minimal PDF or mock the parser.
    # Writing a valid minimal PDF binary is hard in code.
    # Instead, let's mock the `parse_pdf` function in `src.api.routers.ingest`?
    # Or just write a "fake" PDF and hope the test mocks `parse_pdf`.
    # Looking at `test_api_ingest.py` it imports `sample_pdf` so it implementation is needed.
    
    # Let's write a very simple PDF with ReportLab if available or just minimal bytes.
    # Or cleaner: Since I don't want to depend on reportlab, I'll mock `parse_pdf` in the tests that need it.
    # But for integration tests, maybe we want real PDF?
    # I'll create a file named "test.pdf" with some dummy content, but `parse_pdf` will fail if it's not real PDF.
    # The existing `test_api_ingest.py` likely assumed a real PDF or `sample_pdf` fixture provided one.
    
    # I'll try to find if there is a real PDF in the repo.
    # `list_dir` showed no PDFs. 
    # I'll generate a minimal valid PDF content here.
    
    # Minimal PDF text
    pdf_content = (
        b"%PDF-1.1\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Contents 4 0 R/Resources<<>>>>endobj\n"
        b"4 0 obj<</Length 44>>stream\n"
        b"BT\n/F1 12 Tf\n100 700 Td\n(Hello World) Tj\nET\nendstream\nendobj\n"
        b"xref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n0000000101 00000 n \n0000000188 00000 n \n"
        b"trailer<</Size 5/Root 1 0 R>>startxref\n282\n%%EOF\n"
    )
    
    p = tmp_path / "test.pdf"
    p.write_bytes(pdf_content)
    return p


@pytest.fixture
def valid_pdf_bytes(sample_pdf: Path) -> bytes:
    """Return the sample PDF as raw bytes for tests that expect bytes input."""
    return sample_pdf.read_bytes()
