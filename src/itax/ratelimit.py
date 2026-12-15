"""Per-client sliding-window rate limit (default 20 requests / 60 s on /v1/*).

In-process on purpose: the service runs as a single async worker behind Caddy, so a shared
store (Redis) would add an operational dependency for no benefit. If the service is ever
scaled out, swap `SlidingWindowLimiter` for a Redis implementation with the same interface.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from starlette.requests import Request


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> tuple[bool, int, float]:
        """Return (allowed, remaining, retry_after_s) and record the hit if allowed."""
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            return False, 0, self.window_s - (now - hits[0])
        hits.append(now)
        if len(self._hits) > 50_000:  # bound memory under a flood of distinct keys
            self._evict(now)
        return True, self.limit - len(hits), 0.0

    def _evict(self, now: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window_s]:
            del self._hits[key]


TRUSTED_PROXIES = {"127.0.0.1", "::1"}


def client_ip(request: Request) -> str:
    """Real client IP, trusting proxy headers only when the TCP peer is our local Caddy.

    Caddy resolves the client itself (it trusts CF-Connecting-IP only from Cloudflare's
    published ranges) and passes the result as X-Real-IP. X-Forwarded-For is the fallback,
    and its first hop is the original client. Anyone reaching the app directly is judged
    by their socket address, so spoofed headers don't help them.
    """
    peer = request.client.host if request.client else "unknown"
    if peer not in TRUSTED_PROXIES:
        return peer
    if real := request.headers.get("x-real-ip"):
        return real.strip()
    if forwarded := request.headers.get("x-forwarded-for"):
        return forwarded.split(",")[0].strip()
    return peer
