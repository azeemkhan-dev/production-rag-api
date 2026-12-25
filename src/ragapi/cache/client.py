"""Redis connection that gives up quickly."""

from __future__ import annotations

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError


def connect(url: str, timeout_s: float = 0.25) -> Redis:
    """The client's defaults retry ten times with growing pauses, so with Redis down one
    lookup took over 8 seconds. Here a dropped connection is retried once and a timeout
    never is.
    """
    return Redis.from_url(
        url,
        socket_timeout=timeout_s,
        socket_connect_timeout=timeout_s,
        retry=Retry(NoBackoff(), 1, supported_errors=(ConnectionError,)),
        max_connections=100,
    )
