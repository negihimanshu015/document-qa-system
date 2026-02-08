"""Simple in-memory rate limiting dependency."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, Tuple

from fastapi import HTTPException, Request, status

from config.settings import get_settings

class RateLimiter:
    """
    Simple in-memory rate limiter based on sliding window or fixed window.
    Here we use a simple token bucket or fixed window approach.
    """
    def __init__(self, requests_per_minute: int = 60) -> None:
        self.rpm = requests_per_minute
        self._hits: Dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        window_start = now - 60.0
        
        # Clean up old hits
        self._hits[client_id] = [t for t in self._hits[client_id] if t > window_start]
        
        if len(self._hits[client_id]) >= self.rpm:
            return False
        
        self._hits[client_id].append(now)
        return True

# Global limiter instance
_limiter = RateLimiter(requests_per_minute=60)

async def check_rate_limit(request: Request) -> None:
    """
    Check rate limit for the client IP or API key.
    """
    settings = get_settings()
    
    # Identify client by API Key (if present) or IP
    client_id = request.headers.get("x-api-key")
    if not client_id:
        client_id = request.client.host if request.client else "unknown"
        
    if not _limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
        )
