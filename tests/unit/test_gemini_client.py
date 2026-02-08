
import pytest
from unittest.mock import AsyncMock, patch
from src.llm.gemini_client import GeminiClient, GeminiClientConfig, GeminiResponse


@pytest.fixture
def gemini_config():
    return GeminiClientConfig(
        api_key="test-key",
        model="gemini-pro",
        max_tokens=100,
        temperature=0.7
    )


async def test_generate_content_success(gemini_config):
    """Test successful content generation."""
    with patch("httpx.AsyncClient.post") as mock_post:
        # Mock successful response
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Hello world"}]
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(gemini_config)
        response = await client.generate_content("Hi")
        
        assert isinstance(response, GeminiResponse)
        assert response.text == "Hello world"
        
        await client.aclose()


async def test_generate_content_empty_response(gemini_config):
    """Test handling of empty but valid response (e.g. safety block)."""
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_response = AsyncMock()
        mock_response.status_code = 200
        # Determine how the code handles empty candidates or parts.
        # Based on _extract_response, it might key error if candidates is empty.
        # But if candidates has empty text, it returns empty string.
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": ""}] 
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(gemini_config)
        response = await client.generate_content("Hi")
        assert response.text == ""
        await client.aclose()
