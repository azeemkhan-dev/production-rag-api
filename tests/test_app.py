from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from ragapi import __version__
from ragapi.api.app import create_app, seed
from ragapi.api.auth import parse_keys
from ragapi.generation.prompts import NO_ANSWER
from ragapi.generation.providers import ProviderError
from ragapi.service.rag import NO_ANSWER_TEXT, RagService
from ragapi.settings import Settings
from tests.conftest import BAKERY, DEMO, RIVER

pytestmark = pytest.mark.asyncio
ASK = {"question": "Which bakery won a prize for rye bread?"}


class Scripted:
    """Provider that replays fixed pieces, then optionally fails."""

    name = "scripted"

    def __init__(self, *pieces: str, error: Exception | None = None) -> None:
        self.pieces = pieces
        self.error = error

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        for piece in self.pieces:
            yield piece
        if self.error:
            raise self.error


def events(body: str) -> list[tuple[str, Any]]:
    out = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        out.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


async def test_health_and_ready_need_no_key(client: httpx.AsyncClient) -> None:
    client.headers.pop("Authorization")
    assert (await client.get("/healthz")).json() == {"status": "ok", "version": __version__}
    assert (await client.get("/readyz")).json()["checks"] == {"qdrant": True}


async def test_answer_quotes_the_document(client: httpx.AsyncClient) -> None:
    body = (await client.post("/v1/query", json=ASK)).json()
    assert body["answered"] is True
    assert body["answer"].endswith("[1]")
    citation = body["citations"][0]
    assert citation["document"] == "Bakery News"
    assert BAKERY[citation["start"] : citation["end"]] == citation["quote"]
    assert [p["used"] for p in body["passages"]].count(True) == 1
    assert set(body["timings_ms"]) == {"search", "generate", "total"}


async def test_unanswerable_question_is_refused(client: httpx.AsyncClient) -> None:
    body = (await client.post("/v1/query", json={"question": "Who chairs the moon club?"})).json()
    assert (body["answered"], body["answer"], body["citations"]) == (False, NO_ANSWER_TEXT, [])


async def test_answer_without_a_valid_citation_is_not_shown(
    client: httpx.AsyncClient, service: RagService
) -> None:
    service.provider = Scripted("Trust me, it was Bob. [9]")
    body = (await client.post("/v1/query", json=ASK)).json()
    assert (body["answered"], body["answer"]) == (False, NO_ANSWER_TEXT)


async def test_stream_ends_with_the_checked_answer(client: httpx.AsyncClient) -> None:
    reply = await client.post("/v1/query", json={**ASK, "stream": True})
    assert reply.headers["content-type"].startswith("text/event-stream")
    got = events(reply.text)
    assert {name for name, _ in got[:-1]} == {"delta"}
    assert got[-1][0] == "answer"
    assert "".join(d["text"] for _, d in got[:-1]).split() == got[-1][1]["answer"].split()


async def test_stream_never_leaks_the_refusal_marker(
    client: httpx.AsyncClient, service: RagService
) -> None:
    service.provider = Scripted(NO_ANSWER[:4], NO_ANSWER[4:], "\n")
    got = events((await client.post("/v1/query", json={**ASK, "stream": True})).text)
    assert [name for name, _ in got] == ["answer"]
    assert got[0][1]["answered"] is False


async def test_text_that_starts_like_the_marker_is_not_lost(
    client: httpx.AsyncClient, service: RagService
) -> None:
    service.provider = Scripted("NO", " bakery lost. [1]")
    got = events((await client.post("/v1/query", json={**ASK, "stream": True})).text)
    assert got[0] == ("delta", {"text": "NO bakery lost. [1]"})


@pytest.mark.parametrize(
    ("error", "status"), [(ProviderError("secret detail"), 502), (TimeoutError(), 504)]
)
async def test_model_failures(
    client: httpx.AsyncClient, service: RagService, error: Exception, status: int
) -> None:
    service.provider = Scripted("The bakery", error=error)
    reply = await client.post("/v1/query", json=ASK)
    assert reply.status_code == reply.json()["status"] == status
    assert "secret" not in reply.text
    got = events((await client.post("/v1/query", json={**ASK, "stream": True})).text)
    assert (got[-1][0], got[-1][1]["status"]) == ("error", status)


async def test_unexpected_error_hides_details(
    client: httpx.AsyncClient, service: RagService
) -> None:
    service.provider = Scripted(error=RuntimeError("secret detail"))
    reply = await client.post("/v1/query", json=ASK)
    assert reply.status_code == 500
    assert reply.headers["content-type"] == "application/problem+json"
    assert "secret" not in reply.text


@pytest.mark.parametrize("header", ["", "Bearer wrong", "Basic abc", "Bearer "])
async def test_bad_keys_are_refused(client: httpx.AsyncClient, header: str) -> None:
    reply = await client.post("/v1/query", json=ASK, headers={"Authorization": header})
    assert reply.status_code == 401
    assert reply.headers["www-authenticate"] == "Bearer"


async def test_demo_key_can_read_but_not_write(client: httpx.AsyncClient) -> None:
    client.headers["Authorization"] = f"Bearer {DEMO}"
    documents = (await client.get("/v1/documents")).json()
    assert (await client.post("/v1/query", json=ASK)).status_code == 200
    assert (await client.post("/v1/documents", json={"text": "x"})).status_code == 403
    gone = await client.delete(f"/v1/documents/{documents[0]['id']}")
    assert gone.status_code == 403


async def test_key_settings_are_checked() -> None:
    for bad in ("nokey", "a=short", f"a={DEMO},b={DEMO}"):
        with pytest.raises(ValueError):
            parse_keys(Settings(api_keys=SecretStr(bad)))


async def test_document_life_cycle(client: httpx.AsyncClient) -> None:
    text = "Train Times\n\nThe night train to Lisbon leaves at 21:40."
    question = {"question": "When does the night train to Lisbon leave?"}
    created = await client.post("/v1/documents", json={"text": text})
    again = await client.post("/v1/documents", json={"text": f"  {text}\n"})
    assert (created.status_code, again.status_code) == (201, 200)
    assert created.json() == again.json()
    path = f"/v1/documents/{created.json()['id']}"
    assert (await client.get(path)).json()["text"] == text
    assert (await client.post("/v1/query", json=question)).json()["answered"] is True
    assert (await client.delete(path)).status_code == 204
    assert (await client.delete(path)).status_code == 404
    assert (await client.get(path)).status_code == 404
    assert (await client.post("/v1/query", json=question)).json()["answered"] is False


async def test_retrieve_returns_ranks(client: httpx.AsyncClient) -> None:
    body = {"question": "What did the river flood?", "limit": 1}
    passages = (await client.post("/v1/retrieve", json=body)).json()["passages"]
    assert len(passages) == 1
    assert passages[0]["word_rank"] == passages[0]["meaning_rank"] == 1
    assert RIVER[passages[0]["start"] : passages[0]["end"]] == passages[0]["text"]


async def test_invalid_requests(client: httpx.AsyncClient) -> None:
    reply = await client.post("/v1/query", json={"question": "  "})
    assert reply.status_code == 422
    assert reply.json()["errors"][0]["field"] == "question"
    assert (await client.post("/v1/documents", json={"text": "x" * 2001})).status_code == 413
    assert (await client.get("/nowhere")).json()["title"] == "Not Found"


async def test_request_id_is_kept_or_replaced(client: httpx.AsyncClient) -> None:
    kept = await client.get("/healthz", headers={"X-Request-ID": "abc-12345"})
    assert kept.headers["x-request-id"] == "abc-12345"
    replaced = await client.get("/nowhere", headers={"X-Request-ID": "bad id!"})
    assert replaced.headers["x-request-id"] == replaced.json()["request_id"] != "bad id!"


async def test_sample_documents_fill_an_empty_database_only(service: RagService) -> None:
    path = Path("evalsets/mini.json")
    await seed(service, path)
    assert len(service.store.documents) == 20
    first = next(iter(service.store.documents))
    await service.delete_document(first)
    await seed(service, path)
    assert first not in service.store.documents


async def test_page_is_served_only_with_a_demo_key(
    client: httpx.AsyncClient, service: RagService
) -> None:
    assert "Ask the documents" in (await client.get("/")).text
    assert (await client.get("/demo.json")).json() == {"key": DEMO, "examples": []}
    app = create_app(Settings(_env_file=None), service)  # type: ignore[call-arg]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http:
        assert (await http.get("/")).status_code == 404
        assert (await http.get("/demo.json")).status_code == 404
