"""Per-client sliding-window rate limit, in memory.

The Gemini free tier is one shared quota (a few requests a minute, 500 a day), so a public
deployment must stop one visitor from spending it all. A sliding window (not a fixed minute
bucket) never allows a burst of 2x the limit across a bucket boundary. State is per process:
fine for one worker, and for several workers the limit is per worker (documented, not hidden).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, *, max_keys: int = 10_000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window_s, self.max_keys, self._clock = limit, window_s, max_keys, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record one request. None = allowed; otherwise seconds until a slot frees up."""
        if self.limit <= 0:  # 0 disables the limit
            return None
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return max(self.window_s - (now - q[0]), 0.1)
            q.append(now)
            if len(self._hits) > self.max_keys:  # bound memory: drop idle, then oldest clients
                idle = [k for k, v in self._hits.items()
                        if not v or now - v[-1] >= self.window_s]
                for k in idle:
                    del self._hits[k]
                while len(self._hits) > self.max_keys:  # a flood of new clients: evict oldest
                    del self._hits[next(iter(self._hits))]
            return None
