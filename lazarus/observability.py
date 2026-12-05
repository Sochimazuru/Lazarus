"""Console logging and in-process request metrics."""

from __future__ import annotations

import logging
import os
import threading
from collections import defaultdict


def configure_logging() -> None:
    """One console format for every Lazarus module; level from LAZARUS_LOG_LEVEL."""
    logging.basicConfig(
        level=os.getenv("LAZARUS_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


class Metrics:
    """Request counts and latency per route, safe to update from worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count: dict[str, int] = defaultdict(int)
        self._errors: dict[str, int] = defaultdict(int)
        self._seconds: dict[str, float] = defaultdict(float)
        self._max: dict[str, float] = defaultdict(float)

    def record(self, route: str, seconds: float, ok: bool) -> None:
        with self._lock:
            self._count[route] += 1
            self._seconds[route] += seconds
            self._max[route] = max(self._max[route], seconds)
            if not ok:
                self._errors[route] += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                route: {
                    "requests": n,
                    "errors": self._errors[route],
                    "mean_seconds": round(self._seconds[route] / n, 4),
                    "max_seconds": round(self._max[route], 4),
                }
                for route, n in self._count.items()
            }
