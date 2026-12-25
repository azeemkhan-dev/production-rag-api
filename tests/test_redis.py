from __future__ import annotations

import asyncio
import time
from typing import Any

import fakeredis
import httpx
import pytest
from redis.asyncio import Redis

from ragapi.api.app import create_app
from ragapi.cache import client
from ragapi.cache.store import Cache, make_key
from ragapi.limits.limiter import LimiterUnavailable, SlidingWindowLimiter
from ragapi.service.rag import RagService
from ragapi.settings import Settings
from tests.conftest import BAKERY, DEMO, KEY, RIVER

pytestmark = pytest.mark.asyncio
ASK = {"question": "Which bakery won a prize for rye bread?"}


def connect(
    settings: Settings, service: RagService, redis: Redis, key: str = KEY, ip: str = "10.0.0.1"
) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(
        app=create_app(settings, service, redis), raise_app_exceptions=False, client=(ip, 1)
    )
    return httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Authorization": f"Bearer {key}"}
    )


def down() -> Redis:
    """A Redis client whose server isn't there."""
    return client.connect("redis://127.0.0.1:1/0")


class Counting:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    def stream(self, system: str, user: str) -> Any:
        self.calls += 1
        return self.inner.stream(system, user)


async def test_second_ask_comes_from_the_cache(
    settings: Settings, service: RagService, redis: Redis
) -> None:
    await service.add_text(BAKERY)
    service.provider = counter = Counting(service.provider)
    async with connect(settings, service, redis) as http:
        first = (await http.post("/v1/query", json=ASK)).json()
        spaced = {"question": "  Which bakery  won a prize for rye bread? "}
        second = (await http.post("/v1/query", json=spaced)).json()
        streamed = (await http.post("/v1/query", json={**ASK, "stream": True})).text
    assert (first["cache"], second["cache"], counter.calls) == ("miss", "hit", 1)
    assert {k: first[k] for k in ("answer", "citations", "passages")} == {
        k: second[k] for k in ("answer", "citations", "passages")
    }
    assert streamed.startswith("event: answer") and '"hit"' in streamed


async def test_changing_documents_invalidates_answers(
    settings: Settings, service: RagService, redis: Redis
) -> None:
    await service.add_text(BAKERY)
    async with connect(settings, service, redis) as http:

        async def ask() -> str:
            return str((await http.post("/v1/query", json=ASK)).json()["cache"])

        assert [await ask(), await ask()] == ["miss", "hit"]
        added = (await http.post("/v1/documents", json={"text": RIVER})).json()
        assert [await ask(), await ask()] == ["miss", "hit"]
        await http.delete(f"/v1/documents/{added['id']}")
        # Back to the first set of documents, so its answers are right again.
        assert await ask() == "hit"


async def test_answer_is_not_stored_when_documents_change_midway(
    settings: Settings, service: RagService, redis: Redis
) -> None:
    await service.add_text(BAKERY)
    inner = service.provider

    class Slow:
        name = "slow"

        async def stream(self, system: str, user: str) -> Any:
            await service.add_text(RIVER)
            async for piece in inner.stream(system, user):
                yield piece

    service.provider = Slow()
    async with connect(settings, service, redis) as http:
        await http.post("/v1/query", json=ASK)
    assert [k async for k in redis.scan_iter("rag:answer:*")] == []


async def test_vector_cache_round_trip(redis: Redis) -> None:
    cache = Cache(redis, 60)
    assert await cache.get_vector("q", "m") is None
    await cache.set_vector([0.5, -0.25], "q", "m")
    assert await cache.get_vector(" q ", "m") == [0.5, -0.25]
    assert await cache.get_vector("q", "other") is None
    assert 0 < await redis.ttl(make_key("vector", "q", "m")) <= 60


async def test_key_parts_cannot_run_together() -> None:
    assert make_key("answer", "ab", "c") != make_key("answer", "a", "bc")


async def test_parallel_requests_never_pass_the_limit(redis: Redis) -> None:
    # Two limiters stand for two API servers.
    servers = [SlidingWindowLimiter(redis), SlidingWindowLimiter(redis)]
    results = await asyncio.gather(*(servers[i % 2].check("a", 10) for i in range(50)))
    decisions = [d for d in results if d]
    assert len(decisions) == 50
    assert sum(d.allowed for d in decisions) == 10
    assert sorted(d.remaining for d in decisions if d.allowed) == list(range(10))


async def test_window_slides(redis: Redis) -> None:
    limiter = SlidingWindowLimiter(redis, window_s=0.6)

    async def allowed() -> bool:
        decision = await limiter.check("a", 2)
        return decision is not None and decision.allowed

    assert await allowed()
    await asyncio.sleep(0.4)
    assert await allowed()
    assert not await allowed()
    await asyncio.sleep(0.3)  # only the first request has left the window
    assert await allowed()
    assert not await allowed()


async def test_callers_are_counted_separately(redis: Redis) -> None:
    limiter = SlidingWindowLimiter(redis)
    for caller in ("a", "b"):
        decision = await limiter.check(caller, 1)
        assert decision is not None and decision.allowed


async def test_limit_over_http(settings: Settings, service: RagService, redis: Redis) -> None:
    settings.rate_limit = 2
    await service.add_text(BAKERY)
    async with connect(settings, service, redis) as http:
        replies = [await http.post("/v1/query", json=ASK) for _ in range(3)]
        assert [r.status_code for r in replies] == [200, 200, 429]
        assert [r.headers["ratelimit-remaining"] for r in replies] == ["1", "0", "0"]
        assert 1 <= int(replies[2].headers["retry-after"]) <= 60
        assert "retry-after" not in replies[0].headers
        assert replies[2].json()["title"] == "Too Many Requests"
        assert (await http.get("/v1/documents")).status_code == 200


async def test_demo_visitors_are_counted_by_address(
    settings: Settings, service: RagService, redis: Redis
) -> None:
    settings.demo_rate_limit = 1
    codes = []
    for ip in ("10.0.0.1", "10.0.0.1", "10.0.0.2"):
        async with connect(settings, service, redis, DEMO, ip) as http:
            codes.append((await http.post("/v1/query", json=ASK)).status_code)
    assert codes == [200, 429, 200]


async def test_redis_down_fail_open(settings: Settings, service: RagService) -> None:
    await service.add_text(BAKERY)
    async with connect(settings, service, down()) as http:
        started = time.perf_counter()
        reply = await http.post("/v1/query", json=ASK)
        # One timeout for the limiter and one for the cache, not one per lookup.
        assert time.perf_counter() - started < 3.5
        assert (reply.status_code, reply.json()["cache"]) == (200, "miss")
        ready = await http.get("/readyz")
        assert ready.status_code == 503 and "redis" in ready.json()["detail"]


async def test_redis_down_fail_closed(settings: Settings, service: RagService) -> None:
    settings.rate_limit_fail_open = False
    async with connect(settings, service, down()) as http:
        assert (await http.post("/v1/query", json=ASK)).status_code == 503
    with pytest.raises(LimiterUnavailable):
        await SlidingWindowLimiter(down(), fail_open=False).check("a", 1)


async def test_cache_comes_back_after_its_rest() -> None:
    cache = Cache(down(), 60, rest_s=0.2)
    assert await cache.get_vector("q", "m") is None
    cache.redis = fakeredis.FakeAsyncRedis()
    await cache.set_vector([1.0], "q", "m")  # still resting, so nothing is stored
    await asyncio.sleep(0.25)
    assert await cache.get_vector("q", "m") is None
    await cache.set_vector([1.0], "q", "m")
    assert await cache.get_vector("q", "m") == [1.0]
