"""arXiv API client for searching papers by description. Used as a tool for Gemini function calling."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import quote_plus
import logging

import httpx

logger = logging.getLogger(__name__)

ARXIV_QUERY_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
DEFAULT_TIMEOUT = 15.0
DEFAULT_MAX_RESULTS = 5


@dataclass(frozen=True, slots=True)
class ArxivResult:
    arxiv_id: str
    title: str
    summary: str
    link: str
    authors: tuple[str, ...]
    published: str


class ArxivClientError(RuntimeError):
    """Raised when an arXiv API request fails."""


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return "".join(el.itertext()).strip()


def search_arxiv(
    query: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[ArxivResult]:
    """
    Search arXiv by a free-text description. Returns a list of matching papers.
    """
    if not query or not query.strip():
        return []

    search_query = f"all:{quote_plus(query.strip())}"
    params = {"search_query": search_query, "start": 0, "max_results": max_results}
    try:
        response = httpx.get(ARXIV_QUERY_URL, params=params, timeout=timeout)
    except httpx.HTTPError as e:
        logger.warning("arXiv request failed: %s", e)
        raise ArxivClientError("arXiv request failed") from e

    if response.status_code >= 400:
        logger.warning("arXiv API error: %s %s", response.status_code, response.text[:200])
        raise ArxivClientError(f"arXiv API error ({response.status_code})")

    results: list[ArxivResult] = []
    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as e:
        logger.warning("arXiv response parse failed: %s", e)
        raise ArxivClientError("Invalid arXiv response") from e

    for entry in root.findall("atom:entry", ATOM_NS):
        id_el = entry.find("atom:id", ATOM_NS)
        arxiv_id = _text(id_el).strip().split("/")[-1] if id_el is not None else ""
        title_el = entry.find("atom:title", ATOM_NS)
        title = _text(title_el).replace("\n", " ").strip()
        summary_el = entry.find("atom:summary", ATOM_NS)
        summary = _text(summary_el).replace("\n", " ").strip()
        link = ""
        for link_el in entry.findall("atom:link", ATOM_NS):
            if link_el.get("rel") == "alternate" and link_el.get("href"):
                link = (link_el.get("href") or "").strip()
                break
        authors = tuple(
            _text(a.find("atom:name", ATOM_NS)).strip()
            for a in entry.findall("atom:author", ATOM_NS)
        )
        published_el = entry.find("atom:published", ATOM_NS)
        published = _text(published_el).strip()
        if arxiv_id and title:
            results.append(
                ArxivResult(
                    arxiv_id=arxiv_id,
                    title=title,
                    summary=summary,
                    link=link,
                    authors=authors,
                    published=published,
                )
            )
    return results
