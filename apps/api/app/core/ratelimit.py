"""Small in-memory sliding-window rate limiter.

Good enough for one API process. With several processes the counters are not shared;
the Redis-backed version (ADIP_REDIS_URL) replaces this in a later slice.
"""
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.core.config import get_settings


class SlidingWindow:
    def __init__(self) -> None:
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window: float = 60.0) -> float | None:
        """Returns None if allowed, otherwise the seconds to wait."""
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] >= window:
            q.popleft()
        if len(q) >= limit:
            return window - (now - q[0])
        q.append(now)
        return None

    def reset(self) -> None:
        self.hits.clear()


auth_limiter = SlidingWindow()


def limit_auth(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    wait = auth_limiter.check(f"auth:{ip}", get_settings().rate_limit_auth_per_minute)
    if wait is not None:
        raise HTTPException(429, "Too many attempts. Try again shortly.", headers={"Retry-After": str(int(wait) + 1)})
