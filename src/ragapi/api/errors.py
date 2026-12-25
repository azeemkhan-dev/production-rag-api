"""Errors as application/problem+json (RFC 9457)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ragapi.generation.providers import ProviderError

log = logging.getLogger("ragapi")


def problem_body(request: Request, status: int, detail: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": "about:blank",
        "title": HTTPStatus(status).phrase,
        "status": status,
        "detail": detail,
        "request_id": getattr(request.state, "request_id", None),
        **extra,
    }


def problem(
    request: Request,
    status: int,
    detail: str,
    headers: Mapping[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    return JSONResponse(
        problem_body(request, status, detail, **extra),
        status_code=status,
        headers=dict(headers or {}),
        media_type="application/problem+json",
    )


def describe(error: Exception) -> tuple[int, str]:
    """Status and public message for a failed answer. Details stay in the log."""
    if isinstance(error, TimeoutError):
        return 504, "The model took too long to answer. Try again."
    if isinstance(error, ProviderError):
        return 502, "The model could not be reached. Try again."
    return 500, "Something went wrong on the server."


def install(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return problem(request, error.status_code, str(error.detail), error.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        errors = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]}
            for e in error.errors()
        ]
        return problem(request, 422, "The request is not valid.", errors=errors)

    async def failed(request: Request, error: Exception) -> JSONResponse:
        status, detail = describe(error)
        log.error("request %s failed", getattr(request.state, "request_id", "-"), exc_info=error)
        return problem(request, status, detail)

    for kind in (TimeoutError, ProviderError, Exception):
        app.add_exception_handler(kind, failed)
