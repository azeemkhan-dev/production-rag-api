"""API keys, sent as `Authorization: Bearer <key>`."""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import HTTPException, Request

from ragapi.limits.limiter import LimiterUnavailable, SlidingWindowLimiter
from ragapi.settings import Settings


@dataclass(frozen=True)
class Caller:
    name: str
    can_write: bool


def parse_keys(settings: Settings) -> list[tuple[bytes, Caller]]:
    keys: list[tuple[bytes, Caller]] = []
    for pair in filter(None, (p.strip() for p in settings.api_keys.get_secret_value().split(","))):
        name, separator, key = pair.partition("=")
        if not separator or not name.strip() or len(key.strip()) < 16:
            raise ValueError("RAGAPI_API_KEYS needs name=key pairs with keys of 16+ characters")
        keys.append((key.strip().encode(), Caller(name.strip(), can_write=True)))
    if demo := settings.demo_key.get_secret_value().strip():
        keys.append((demo.encode(), Caller("demo", can_write=False)))
    if len({k for k, _ in keys}) != len(keys) or len({c.name for _, c in keys}) != len(keys):
        raise ValueError("API key names and keys must be unique")
    return keys


def authenticate(request: Request) -> Caller:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    found: Caller | None = None
    if scheme.lower() == "bearer":
        given = token.strip().encode()
        # Compare with every key, so timing doesn't show which one came close.
        for key, caller in request.app.state.keys:
            if hmac.compare_digest(key, given):
                found = caller
    if found is None:
        raise HTTPException(
            401, "Send a valid API key as a bearer token.", {"WWW-Authenticate": "Bearer"}
        )
    request.state.caller = found
    return found


def require_writer(request: Request) -> Caller:
    caller = authenticate(request)
    if not caller.can_write:
        raise HTTPException(403, "This key can ask questions but can't change documents.")
    return caller


async def rate_limit(request: Request) -> None:
    limiter: SlidingWindowLimiter | None = request.app.state.limiter
    if limiter is None:
        return
    settings: Settings = request.app.state.settings
    caller: Caller = request.state.caller
    name, limit = f"key:{caller.name}", settings.rate_limit
    if not caller.can_write:
        # All visitors share the demo key, so count them by address.
        address = request.client.host if request.client else "unknown"
        name, limit = f"demo:{address}", settings.demo_rate_limit
    try:
        decision = await limiter.check(name, limit)
    except LimiterUnavailable:
        raise HTTPException(503, "Rate limits can't be checked right now. Try again.") from None
    if decision is None:
        return
    # RequestContextMiddleware adds these to whatever response goes out.
    request.state.rate_headers = decision.headers()
    if not decision.allowed:
        raise HTTPException(429, f"Too many requests. Try again in {decision.reset_s} seconds.")
