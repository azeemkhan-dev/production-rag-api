"""FastAPI application factory. Run with `uvicorn --factory ragapi.api.app:create_app`."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from qdrant_client import QdrantClient
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragapi import __version__
from ragapi.api import errors, routes
from ragapi.api.auth import parse_keys
from ragapi.cache.client import connect
from ragapi.cache.store import Cache
from ragapi.chunking import RecursiveChunker
from ragapi.generation.providers import ExtractiveProvider, GeminiProvider, Provider
from ragapi.limits.limiter import SlidingWindowLimiter
from ragapi.retrieval.embeddings import Embedder, FastEmbedder, HashEmbedder
from ragapi.service.rag import RagService
from ragapi.settings import Settings

log = logging.getLogger("ragapi")
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")


class RequestContextMiddleware:
    """Gives every request an id and adds the id and rate-limit headers to the response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get("x-request-id", "")
        request_id = given if _REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers.update(scope["state"].get("rate_headers", {}))
            await send(message)

        await self.app(scope, receive, send_with_id)


def build_service(settings: Settings, cache: Cache | None = None) -> RagService:
    client = (
        QdrantClient(url=settings.qdrant_url)
        if settings.qdrant_url
        else QdrantClient(
            path=str(settings.data_dir / "qdrant"), force_disable_check_same_thread=True
        )
    )
    embedder: Embedder = (
        HashEmbedder()
        if settings.embedder == "hash"
        else FastEmbedder(cache_dir=settings.data_dir / "models")
    )
    provider: Provider = ExtractiveProvider()
    if settings.provider == "gemini":
        key = settings.gemini_api_key.get_secret_value()
        if not key:
            raise ValueError("RAGAPI_PROVIDER=gemini needs RAGAPI_GEMINI_API_KEY")
        provider = GeminiProvider(settings.gemini_model, key)
    return RagService(
        client,
        embedder,
        RecursiveChunker(),
        provider,
        top_k=settings.top_k,
        answer_timeout_s=settings.answer_timeout_s,
        cache=cache,
    )


def create_app(
    settings: Settings | None = None,
    service: RagService | None = None,
    redis: Redis | None = None,
) -> FastAPI:
    config = settings or Settings()
    keys = parse_keys(config)
    if not keys:
        log.warning("no API keys are set, so every /v1 request will be refused")

    if redis is None and config.redis_url:
        redis = connect(config.redis_url)
    cache = Cache(redis, config.cache_ttl_s) if redis else None
    if service is not None:
        service.cache = cache

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:
            app.state.service = await asyncio.to_thread(build_service, config, cache)
        yield
        if redis is not None:
            await redis.aclose()

    app = FastAPI(
        title="Production RAG API",
        version=__version__,
        description="Questions answered from your documents, with citations.",
        lifespan=lifespan,
    )
    app.state.settings = config
    app.state.keys = keys
    app.state.service = service
    app.state.limiter = (
        SlidingWindowLimiter(redis, config.rate_window_s, config.rate_limit_fail_open)
        if redis
        else None
    )
    errors.install(app)
    app.include_router(routes.router)
    app.add_middleware(RequestContextMiddleware)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """The process is up."""
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        """The databases can be reached, so requests can be served."""
        checks: dict[str, bool] = {}
        try:
            await asyncio.wait_for(
                asyncio.to_thread(app.state.service.client.get_collections), timeout=3
            )
            checks["qdrant"] = True
        except Exception:
            log.warning("qdrant is not reachable", exc_info=True)
            checks["qdrant"] = False
        if redis is not None:
            try:
                await redis.ping()
                checks["redis"] = True
            except RedisError:
                log.warning("redis is not reachable", exc_info=True)
                checks["redis"] = False
        if not all(checks.values()):
            down = ", ".join(name for name, ok in checks.items() if not ok)
            raise HTTPException(503, f"Not reachable: {down}")
        return {"status": "ready", "checks": checks}

    return app
