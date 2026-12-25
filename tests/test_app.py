from __future__ import annotations

import httpx
import pytest

from ragapi import __version__
from ragapi.api.app import create_app


@pytest.mark.asyncio
async def test_healthz() -> None:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}
