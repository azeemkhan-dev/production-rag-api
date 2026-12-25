"""Sliding-window rate limiter shared by every API server through Redis."""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger("ragapi")


class LimiterUnavailable(RuntimeError):
    """Redis can't be reached and the limiter is set to refuse requests then."""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    limit: int
    remaining: int
    reset_s: int  # until the oldest counted request leaves the window

    def headers(self) -> dict[str, str]:
        headers = {
            "RateLimit-Limit": str(self.limit),
            "RateLimit-Remaining": str(self.remaining),
            "RateLimit-Reset": str(self.reset_s),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.reset_s)
        return headers


class SlidingWindowLimiter:
    def __init__(self, redis: Redis, window_s: float = 60.0, fail_open: bool = True) -> None:
        self.window_us = round(window_s * 1_000_000)
        self.fail_open = fail_open
        source = files("ragapi.limits").joinpath("sliding_log.lua").read_text(encoding="utf-8")
        self._script: Any = redis.register_script(source)

    async def check(self, caller: str, limit: int) -> Decision | None:
        """Count one request. None means Redis is down and the request may pass.

        Refused requests aren't counted, so a client that keeps retrying gets through as
        soon as a place is free.
        """
        try:
            allowed, remaining, wait_us = await self._script(
                keys=[f"rag:limit:{caller}"], args=[limit, self.window_us, uuid.uuid4().hex]
            )
        except RedisError as error:
            log.warning("rate limiter cannot reach redis", exc_info=True)
            if self.fail_open:
                return None
            raise LimiterUnavailable from error
        reset_s = max(1, math.ceil(int(wait_us) / 1_000_000))
        return Decision(bool(allowed), limit, int(remaining), reset_s)
