
import pytest
from pathlib import Path
import io

from src.ingestion.pdf_parser import parse_pdf, PDFParserError, ParsedPDF


def test_parse_pdf_valid_path(sample_pdf: Path):
    """Test parsing a valid PDF from a file path."""
    parsed = parse_pdf(sample_pdf)
    assert isinstance(parsed, ParsedPDF)
    assert parsed.page_count == 1
    # Parser now extracts the page text from the sample PDF
    assert parsed.full_text.strip() == "Hello World"


def test_parse_pdf_valid_bytes(valid_pdf_bytes: bytes):
    """Test parsing a valid PDF from bytes."""
    parsed = parse_pdf(valid_pdf_bytes)
    assert isinstance(parsed, ParsedPDF)
    assert parsed.page_count == 1


def test_parse_pdf_empty_bytes():
    """Test that empty bytes raise an error."""
    with pytest.raises(PDFParserError, match="Empty PDF bytes"):
        parse_pdf(b"")


def test_parse_pdf_invalid_path():
    """Test that a non-existent path raises an error."""
    with pytest.raises(PDFParserError, match="Not a file"):
        parse_pdf(Path("non_existent_file.pdf"))


def test_parse_pdf_invalid_type():
    """Test that invalid input types raise an error."""
    with pytest.raises(PDFParserError, match="Expected bytes or Path"):
        parse_pdf("just a string")  # type: ignore
