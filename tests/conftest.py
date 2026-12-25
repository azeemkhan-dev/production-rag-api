from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import SecretStr
from qdrant_client import QdrantClient

from ragapi.api.app import create_app
from ragapi.chunking import RecursiveChunker
from ragapi.generation.providers import ExtractiveProvider
from ragapi.retrieval.embeddings import HashEmbedder
from ragapi.service.rag import RagService
from ragapi.settings import Settings

KEY = "test-key-0123456789"
DEMO = "demo-key-0123456789"

RIVER = (
    "River Report\n\nThe river flooded the old market on 3 May. "
    "Repairs to the market cost 40,000 crowns.\n\nThe school stayed open all week."
)
BAKERY = "Bakery News\n\nThe bakery on Hill Street won a prize for its rye bread."


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        api_keys=SecretStr(f"tester={KEY}"),
        demo_key=SecretStr(DEMO),
        max_document_chars=2_000,
    )


@pytest.fixture
def service() -> RagService:
    return RagService(
        QdrantClient(location=":memory:"), HashEmbedder(), RecursiveChunker(), ExtractiveProvider()
    )


@pytest.fixture
def app(settings: Settings, service: RagService) -> FastAPI:
    return create_app(settings, service)


@pytest_asyncio.fixture
async def client(app: FastAPI, service: RagService) -> AsyncIterator[httpx.AsyncClient]:
    await service.add_text(RIVER)
    await service.add_text(BAKERY)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Authorization": f"Bearer {KEY}"}
    ) as http:
        yield http
