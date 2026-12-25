"""Cache and rate limiter measurements against running servers.

    python scripts/load_test.py http://api:8000 http://api2:8000

Prints JSON. Run it through scripts/bench.sh, which starts everything it needs.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from redis.asyncio import Redis

from ragapi.limits.limiter import SlidingWindowLimiter

CLIENTS = 8
REPEATS = 5
LOAD_KEY = "load-test-key-000001"
LIMIT_KEY = "limit-test-key-00001"


def summary(times: list[float], elapsed: float | None = None) -> dict[str, float]:
    cuts = statistics.quantiles(times, n=100, method="inclusive")
    out = {"requests": len(times), "p50_ms": round(cuts[49], 2), "p95_ms": round(cuts[94], 2)}
    if elapsed:
        out["per_second"] = round(len(times) / elapsed, 1)
    return out


async def ask_all(http: httpx.AsyncClient, questions: list[str], expect: str) -> dict[str, float]:
    """Ask every question once with CLIENTS requests in flight, and check the cache flag."""
    queue = list(reversed(questions))
    times: list[float] = []

    async def client() -> None:
        while queue:
            question = queue.pop()
            started = time.perf_counter()
            reply = await http.post("/v1/query", json={"question": question})
            times.append((time.perf_counter() - started) * 1000)
            reply.raise_for_status()
            if reply.json()["cache"] != expect:
                raise SystemExit(f"expected a cache {expect}, got {reply.json()['cache']}")

    started = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(CLIENTS)))
    return summary(times, time.perf_counter() - started)


async def cache_test(url: str, redis: Redis, questions: list[str]) -> dict[str, Any]:
    for kind in ("answer", "vector", "limit"):
        async for key in redis.scan_iter(f"rag:{kind}:*"):
            await redis.delete(key)
    headers = {"Authorization": f"Bearer {LOAD_KEY}"}
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60) as http:
        # Open the connections first, so neither run pays for that.
        await asyncio.gather(*(http.get("/healthz") for _ in range(CLIENTS)))
        cold = await ask_all(http, questions, "miss")
        warm = await ask_all(http, questions * REPEATS, "hit")
    return {"clients": CLIENTS, "cold": cold, "warm": warm}


async def limiter_test(urls: list[str], question: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {LIMIT_KEY}"}
    limits = httpx.Limits(max_connections=50)
    async with httpx.AsyncClient(headers=headers, timeout=60, limits=limits) as http:
        body = {"question": question}
        first = await http.post(f"{urls[0]}/v1/query", json=body)
        limit = int(first.headers["ratelimit-limit"])
        started = time.perf_counter()
        replies = await asyncio.gather(
            *(http.post(f"{urls[i % len(urls)]}/v1/query", json=body) for i in range(limit + 200))
        )
        elapsed = time.perf_counter() - started
    if elapsed > 55:
        raise SystemExit("too slow: the first requests had already left the window")
    codes = Counter([first.status_code, *(r.status_code for r in replies)])
    return {
        "servers": len(urls),
        "limit": limit,
        "sent": limit + 201,
        "accepted": codes[200],
        "refused_429": codes[429],
        "other": sum(n for code, n in codes.items() if code not in (200, 429)),
    }


async def limiter_cost(redis: Redis) -> dict[str, float]:
    limiter = SlidingWindowLimiter(redis)
    times = []
    for _ in range(1000):
        started = time.perf_counter()
        await limiter.check("cost", 500)
        times.append((time.perf_counter() - started) * 1000)
    return summary(times)


async def main(urls: list[str]) -> int:
    mini = json.loads(Path("evalsets/mini.json").read_text(encoding="utf-8"))
    questions = [q["text"] for q in mini["questions"]]
    redis = Redis.from_url(os.environ["REDIS_URL"])
    result: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.machine()}, {os.cpu_count()} processors, Linux in Docker",
        "cache": await cache_test(urls[0], redis, questions),
        "limiter": await limiter_test(urls, questions[0]),
        "limiter_check": await limiter_cost(redis),
    }
    await redis.aclose()
    print(json.dumps(result, indent=1))
    limiter = result["limiter"]
    exact = limiter["accepted"] == limiter["limit"] and limiter["other"] == 0
    if not exact:
        print("FAILED: the limiter did not accept exactly its limit", file=sys.stderr)
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
