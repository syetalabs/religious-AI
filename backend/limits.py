"""In-memory request limits, so one visitor cannot use up the free AI allowance."""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

_lock = threading.Lock()
_hits: dict[tuple[str, str], deque] = defaultdict(deque)

# action -> (requests per minute, requests per day) for one visitor
LIMITS = {
    "chat":   (12, 200),
    "listen": (12, 200),
    "speak":  (30, 400),
}
_DAY = 86_400
_MAX_VISITORS = 5_000


def _visitor(request: Request) -> str:
    # Render's proxy puts the visitor's address first
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def check_limit(request: Request, action: str) -> None:
    per_minute, per_day = LIMITS[action]
    now, key = time.time(), (_visitor(request), action)
    with _lock:
        if len(_hits) > _MAX_VISITORS:
            for old in [k for k, v in _hits.items() if not v or v[-1] < now - _DAY]:
                del _hits[old]
        hits = _hits[key]
        while hits and hits[0] < now - _DAY:
            hits.popleft()
        if len(hits) >= per_day or sum(t > now - 60 for t in hits) >= per_minute:
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a little.")
        hits.append(now)
