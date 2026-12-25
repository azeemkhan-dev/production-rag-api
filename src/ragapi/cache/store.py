"""Exact answer cache and question-vector cache."""

from __future__ import annotations

import hashlib
import json
import logging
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
    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self.redis = redis
        self.ttl_s = ttl_s

    async def _get(self, key: str) -> bytes | None:
        try:
            value: Any = await self.redis.get(key)
            return value if isinstance(value, bytes) else None
        except RedisError:
            log.warning("cache read failed", exc_info=True)
            return None

    async def _set(self, key: str, value: bytes) -> None:
        try:
            await self.redis.set(key, value, ex=self.ttl_s)
        except RedisError:
            log.warning("cache write failed", exc_info=True)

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
