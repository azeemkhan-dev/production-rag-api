"""Exact answer cache and question-vector cache."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

import numpy as np
from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger("ragapi")


def make_key(kind: str, *parts: str) -> str:
    """Hash the parts as JSON, so ("ab", "c") and ("a", "bc") get different keys."""
    return f"rag:{kind}:{hashlib.sha256(json.dumps(parts).encode()).hexdigest()}"


def normalize(question: str) -> str:
    """Only spacing is ignored. Case can carry meaning ("US" and "us"), so it stays."""
    return " ".join(question.split())


class Cache:
    """After a failed call the cache leaves Redis alone for `rest_s`, so an outage costs a
    request one timeout and not one for every lookup."""

    def __init__(self, redis: Redis, ttl_s: int, rest_s: float = 5.0) -> None:
        self.redis = redis
        self.ttl_s = ttl_s
        self.rest_s = rest_s
        self._resting_until = 0.0

    def _resting(self) -> bool:
        return time.monotonic() < self._resting_until

    def _failed(self, action: str) -> None:
        self._resting_until = time.monotonic() + self.rest_s
        log.warning("cache %s failed", action, exc_info=True)

    async def _get(self, key: str) -> bytes | None:
        if self._resting():
            return None
        try:
            value: Any = await self.redis.get(key)
            return value if isinstance(value, bytes) else None
        except RedisError:
            self._failed("read")
            return None

    async def _set(self, key: str, value: bytes) -> None:
        if self._resting():
            return
        try:
            await self.redis.set(key, value, ex=self.ttl_s)
        except RedisError:
            self._failed("write")

    async def get_answer(self, question: str, *context: str) -> bytes | None:
        """`context` is everything else that shapes the answer, such as the index version."""
        return await self._get(make_key("answer", normalize(question), *context))

    async def set_answer(self, value: bytes, question: str, *context: str) -> None:
        await self._set(make_key("answer", normalize(question), *context), value)

    async def get_vector(self, question: str, model: str) -> list[float] | None:
        raw = await self._get(make_key("vector", normalize(question), model))
        return None if raw is None else [float(x) for x in np.frombuffer(raw, dtype="<f4")]

    async def set_vector(self, vector: list[float], question: str, model: str) -> None:
        raw = np.asarray(vector, dtype="<f4").tobytes()
        await self._set(make_key("vector", normalize(question), model), raw)
