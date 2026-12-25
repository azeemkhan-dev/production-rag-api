"""The /v1 endpoints."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from ragapi.api.auth import authenticate, rate_limit, require_writer
from ragapi.api.errors import describe, problem_body
from ragapi.api.schemas import (
    DocumentOut,
    DocumentRequest,
    DocumentText,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    document_out,
    passages_out,
    query_out,
)
from ragapi.generation.prompts import PROMPT_VERSION
from ragapi.service.rag import RagService

log = logging.getLogger("ragapi")

router = APIRouter(prefix="/v1", dependencies=[Depends(authenticate)])


def get_service(request: Request) -> RagService:
    service: RagService = request.app.state.service
    return service


Service = Annotated[RagService, Depends(get_service)]


def titles(service: RagService) -> dict[str, str]:
    return {d.id: d.title for d in list(service.store.documents.values())}


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(rate_limit)])
async def query(body: QueryRequest, request: Request, service: Service) -> Any:
    """Answer a question with citations.

    With `stream: true` the reply is `text/event-stream`: `delta` events carry text as it
    is written, and a last `answer` event carries the checked answer in the normal format.
    """
    if body.stream:
        return StreamingResponse(
            _stream(body.question, request, service),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
    async for piece in cached_answer(body.question, service):
        if isinstance(piece, QueryResponse):
            return piece
    raise RuntimeError("the answer never finished")


async def cached_answer(question: str, service: RagService) -> AsyncIterator[str | QueryResponse]:
    started = time.perf_counter()
    version = service.version
    context = (version, PROMPT_VERSION, service.provider.name, str(service.top_k))
    if service.cache and (stored := await service.cache.get_answer(question, *context)):
        reply = QueryResponse.model_validate_json(stored)
        reply.cache = "hit"
        total = round((time.perf_counter() - started) * 1000, 1)
        reply.timings_ms = {"search": 0.0, "generate": 0.0, "total": total}
        yield reply
        return
    async for piece in service.answer(question):
        if isinstance(piece, str):
            yield piece
            continue
        reply = query_out(piece, titles(service), "miss" if service.cache else "off")
        # If documents changed meanwhile, this answer belongs to neither version.
        if service.cache and service.version == version:
            data = reply.model_dump_json().encode()
            await service.cache.set_answer(data, question, *context)
        yield reply


async def _stream(question: str, request: Request, service: RagService) -> AsyncIterator[str]:
    try:
        async for piece in cached_answer(question, service):
            if isinstance(piece, QueryResponse):
                yield _event("answer", piece.model_dump())
            else:
                yield _event("delta", {"text": piece})
    except Exception as error:  # the 200 has been sent, so report it inside the stream
        log.error("stream %s failed", request.state.request_id, exc_info=error)
        yield _event("error", problem_body(request, *describe(error)))


@router.post("/retrieve", dependencies=[Depends(rate_limit)])
async def retrieve(body: RetrieveRequest, service: Service) -> RetrieveResponse:
    """Search only. No model is called."""
    hits = await service.search(body.question, body.limit)
    return RetrieveResponse(passages=passages_out(hits, titles(service)))


@router.get("/documents")
async def list_documents(service: Service) -> list[DocumentOut]:
    documents = list(service.store.documents.values())
    return sorted((document_out(d) for d in documents), key=lambda d: (d.title, d.id))


@router.get("/documents/{document_id}")
async def get_document(document_id: str, service: Service) -> DocumentText:
    document = service.store.documents.get(document_id)
    if document is None:
        raise HTTPException(404, "There is no document with this id.")
    return DocumentText(**document_out(document).model_dump(), text=document.text)


@router.post(
    "/documents", status_code=201, dependencies=[Depends(require_writer), Depends(rate_limit)]
)
async def add_document(
    body: DocumentRequest, request: Request, response: Response, service: Service
) -> DocumentOut:
    """Add a document. Sending the same text again returns 200 and the existing id."""
    limit = request.app.state.settings.max_document_chars
    if len(body.text) > limit:
        raise HTTPException(413, f"Documents can have up to {limit:,} characters.")
    document, created = await service.add_text(body.text)
    if not created:
        response.status_code = 200
    return document_out(document)


@router.delete("/documents/{document_id}", status_code=204, dependencies=[Depends(require_writer)])
async def delete_document(document_id: str, service: Service) -> None:
    if not await service.delete_document(document_id):
        raise HTTPException(404, "There is no document with this id.")
