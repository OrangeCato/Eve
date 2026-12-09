
import time
from collections import deque
from threading import Lock

from fastapi import HTTPException
from backend.config import settings


class RateLimiter:
    def __init__(self):
        self.hits = {}
        self.global_hits = deque()
        self.lock = Lock()

    def check(self, client_id: str):
        now = time.monotonic()
        cutoff = now - settings.RL_WINDOW

        with self.lock:
            for key, timestamps in list(
                self.hits.items()
            ):
                while (
                    timestamps
                    and timestamps[0] <= cutoff
                ):
                    timestamps.popleft()

                if not timestamps:
                    del self.hits[key]

            while (
                self.global_hits
                and self.global_hits[0] <= cutoff
            ):
                self.global_hits.popleft()

            if len(self.global_hits) >= settings.GLOBAL_RL_MAX:
                raise HTTPException(
                    status_code=429,
                    headers={
                        "Retry-After": str(
                            settings.RL_WINDOW
                        )
                    },
                    detail={
                        "code": "SERVICE_BUSY",
                        "message": (
                            "E.V.E. is temporarily busy. "
                            "Please try again shortly."
                        ),
                    },
                )

            timestamps = self.hits.setdefault(
                client_id, deque()
            )

            if len(timestamps) >= settings.RL_MAX:
                raise HTTPException(
                    status_code=429,
                    headers={
                        "Retry-After": str(
                            settings.RL_WINDOW
                        )
                    },
                    detail={
                        "code": "RATE_LIMIT",
                        "message": (
                            "Please allow a moment "
                            "before asking another question."
                        ),
                    },
                )

            timestamps.append(now)
            self.global_hits.append(now)


rate_limiter = RateLimiter()
