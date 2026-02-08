
from pathlib import Path
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

def test_ingest_valid_pdf(client: TestClient, sample_pdf: Path, mock_gemini_client: MagicMock):
    """Test successful ingestion of a valid PDF."""
    
    with open(sample_pdf, "rb") as f:
        response = client.post(
            "/ingest",
            files={"file": ("test.pdf", f, "application/pdf")}
        )
    
    assert response.status_code == 200
    data = response.json()
    assert "doc_id" in data
    assert data["page_count"] == 1
    
    # Verify processing happened (files created) but we are using mock settings so
    # checking the temp dir from fixture would require passing that setting or temp dir here.
    # We implicitly trust the 200 OK + response payload for this integration test.


def test_ingest_invalid_extension(client: TestClient):
    """Test rejection of non-PDF files."""
    response = client.post(
        "/ingest",
        files={"file": ("test.txt", b"some text", "text/plain")}
    )
    assert response.status_code == 400
    assert "Only PDF files are allowed" in response.text


def test_ingest_invalid_content_type(client: TestClient, sample_pdf: Path):
    """Test rejection of correct extension but wrong header."""
    with open(sample_pdf, "rb") as f:
        response = client.post(
            "/ingest",
            files={"file": ("test.pdf", f, "image/jpeg")}
        )
    assert response.status_code == 400
    assert "Content-Type must be application/pdf" in response.text
