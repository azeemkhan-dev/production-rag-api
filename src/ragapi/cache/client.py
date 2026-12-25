"""Redis connection that gives up quickly and stays calm in a burst."""

from __future__ import annotations

from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError


def connect(url: str, timeout_s: float = 0.5, connections: int = 16) -> Redis:
    """Two defaults of the client are changed.

    It retries ten times with growing pauses, so with Redis down one lookup took over
    8 seconds. Here a dropped connection is retried once and a timeout never is.

    It also opens a new connection whenever none is free. In a burst of 700 requests some
    of those timed out, and the limiter, which lets requests pass when Redis fails, let 26
    too many through. With a fixed number of connections the burst waits its turn, and
    connecting gets longer than a lookup because a busy server is slowest at that.
    """
    pool = BlockingConnectionPool.from_url(
        url,
        max_connections=connections,
        timeout=5,
        socket_timeout=timeout_s,
        socket_connect_timeout=2 * timeout_s,
        retry=Retry(NoBackoff(), 1, supported_errors=(ConnectionError,)),
    )
    return Redis.from_pool(pool)
