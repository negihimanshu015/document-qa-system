from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import logging

import httpx
import inspect

from config.settings import get_settings, SettingsError


logger = logging.getLogger(__name__)


class GeminiClientError(RuntimeError):
    """Raised when a Gemini API call fails."""


@dataclass(frozen=True, slots=True)
class FunctionCall:
    name: str
    args: Dict[str, Any]


@dataclass(frozen=True, slots=True)
class GeminiResponse:
    text: Optional[str] = None
    function_call: Optional[FunctionCall] = None



_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


@dataclass(slots=True)
class GeminiClientConfig:
    api_key: str
    model: str
    max_tokens: int
    temperature: float
    base_url: str = _DEFAULT_BASE_URL
    timeout_seconds: float = 30.0


class GeminiClient:
    """
    Minimal, production-oriented wrapper around the Gemini HTTP API.

    This client is intentionally narrow: text-only content generation with
    support for system instructions and basic safety options. It can be
    extended later for multimodal use cases if needed.
    """

    def __init__(self, config: GeminiClientConfig) -> None:
        self._config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate_content(
        self,
        prompt: str | None = None,
        *,
        contents: List[Dict[str, Any]] | None = None,
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> GeminiResponse:
        """
        Generate content (text or function call) given a prompt or conversation history.
        """

        url = f"/models/{self._config.model}:generateContent"

        final_contents: List[Dict[str, Any]] = []

        if system_instruction:
            final_contents.append(
                {
                    "role": "user",
                    "parts": [{"text": system_instruction}],
                }
            )

        if contents:
            final_contents.extend(contents)
        elif prompt:
            final_contents.append(
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            )
        else:
             raise ValueError("Either prompt or contents must be provided.")

        payload: Dict[str, Any] = {}

        if tools:
            payload["tools"] = [{"function_declarations": tools}]

        generation_config: Dict[str, Any] = {
            "maxOutputTokens": max_tokens or self._config.max_tokens,
            "temperature": temperature if temperature is not None else self._config.temperature,
        }

        payload["contents"] = final_contents
        payload["generationConfig"] = generation_config

        if extra_metadata:
            payload["safetySettings"] = _build_safety_settings(extra_metadata.get("safety"))

        params = {"key": self._config.api_key}

        try:
            response = await self._client.post(url, json=payload, params=params)
        except httpx.HTTPError as exc:
            logger.error("Gemini HTTP request failed", exc_info=True)            
            raise GeminiClientError("Gemini HTTP request failed") from exc

        if response.status_code >= 500:
            logger.error("Gemini service error: %s", response.text)            
            raise GeminiClientError(f"Gemini service error ({response.status_code})")

        if response.status_code >= 400:
            logger.warning("Gemini client error: %s", response.text)            
            raise GeminiClientError(f"Gemini client error ({response.status_code})")

        data = response.json()
        # `response.json()` may be a coroutine when the response is a mock
        # (e.g. AsyncMock in tests). If so, await it to get the actual payload.
        if inspect.isawaitable(data):
            data = await data
        try:
            return _extract_response(data)
        except KeyError as exc:
            logger.error("Unexpected Gemini response structure: %s", data, exc_info=True)
            raise GeminiClientError("Unexpected Gemini response structure") from exc


def _extract_response(payload: Mapping[str, Any]) -> GeminiResponse:
    candidates = payload.get("candidates") or []
    if not isinstance(candidates, Iterable) or not candidates:
        raise KeyError("candidates")

    first = candidates[0] or {}
    content = first.get("content") or {}
    parts = content.get("parts") or []
    if not isinstance(parts, Iterable) or not parts:
        raise KeyError("content.parts")

    # Check for function call first
    for part in parts:
        fc = part.get("functionCall")
        if fc:
            return GeminiResponse(
                function_call=FunctionCall(
                    name=fc.get("name"),
                    args=fc.get("args") or {},
                )
            )

    # Fallback to text
    texts: List[str] = []
    for part in parts:
        text = part.get("text")
        if isinstance(text, str):
            texts.append(text)

    if not texts:
        # It's possible to have empty text explicitly, but usually parts has something.
        # If we found no function call and no text, it's an issue unless safety blocked it.
        # For now, return empty text.
        return GeminiResponse(text="")

    return GeminiResponse(text="".join(texts))


def _build_safety_settings(raw: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert a simple safety configuration into the shape expected by Gemini.

    This is deliberately conservative and can be extended later as needed.
    """

    if not raw:
        return []

    categories: Iterable[str] = raw.get("categories", [])  # type: ignore[assignment]
    threshold: str = raw.get("threshold", "BLOCK_ONLY_HIGH")  # type: ignore[assignment]

    settings: List[Dict[str, Any]] = []
    for category in categories:
        if not isinstance(category, str):
            continue
        settings.append(
            {
                "category": category,
                "threshold": threshold,
            }
        )
    return settings


def build_gemini_client() -> GeminiClient:
    """
    Create a GeminiClient instance using process configuration.

    This function is intended to be called during application startup and
    wired into dependency injection for request handlers.
    """

    try:
        settings = get_settings()
    except SettingsError as exc:
        raise GeminiClientError(f"Configuration error: {exc}") from exc

    cfg = GeminiClientConfig(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
    )
    return GeminiClient(cfg)

