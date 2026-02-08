"""Registry of available tools for Gemini function calling."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List

from src.functions.arxiv import search_arxiv, ArxivResult

logger = logging.getLogger(__name__)

def _format_arxiv_results(results: List[ArxivResult]) -> str:
    if not results:
        return "No papers found."
    return json.dumps([
        {
            "arxiv_id": r.arxiv_id,
            "title": r.title,
            "summary": r.summary,
            "link": r.link,
            "published": r.published
        }
        for r in results
    ])

def tool_search_arxiv(query: str) -> str:
    """Search arXiv for papers."""
    try:
        results = search_arxiv(query)
        return _format_arxiv_results(results)
    except Exception as e:
        logger.error(f"Error executing search_arxiv: {e}")
        return f"Error: {str(e)}"

# Tool Definitions
ARXIV_TOOL_DEF = {
    "name": "search_arxiv",
    "description": "Search arXiv for scientific papers by topic or description.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query or topic to find papers about."
            }
        },
        "required": ["query"]
    }
}

TOOLS_DEF = [ARXIV_TOOL_DEF]

# Execution Registry
_REGISTRY: Dict[str, Callable[..., str]] = {
    "search_arxiv": tool_search_arxiv
}

async def execute_tool(name: str, args: Dict[str, Any]) -> str:
    """Execute a tool by name with arguments."""
    func = _REGISTRY.get(name)
    if not func:
        return f"Error: Tool '{name}' not found."
    
    try:
        logger.info(f"Executing tool {name} with args {args}")
        # Currently all tools are sync wrappers
        return func(**args)
    except Exception as e:
        logger.error(f"Tool execution failed: {e}")
        return f"Error executing {name}: {e}"
