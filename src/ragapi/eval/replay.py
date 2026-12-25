"""Provider wrapper that saves every model reply, so a rerun costs no calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from ragapi.generation.providers import Provider, ProviderError


class ReplayProvider:
    def __init__(
        self,
        inner: Provider,
        directory: Path,
        *,
        pause_s: float = 0.0,
        max_calls: int = 250,
        attempts: int = 4,
        backoff_s: float = 20.0,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.directory = directory
        self.pause_s = pause_s
        self.max_calls = max_calls
        self.attempts = attempts
        self.backoff_s = backoff_s
        self.calls = 0
        self._last = 0.0

    async def complete(self, system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([self.name, system, user]).encode()).hexdigest()
        path = self.directory / f"{key[:32]}.json"
        if path.exists():
            return str(json.loads(path.read_text(encoding="utf-8"))["reply"])
        for attempt in range(1, self.attempts + 1):
            if self.calls >= self.max_calls:
                raise RuntimeError(f"stopped after {self.calls} model calls")
            await asyncio.sleep(max(0.0, self._last + self.pause_s - time.monotonic()))
            self.calls += 1
            self._last = time.monotonic()
            try:
                reply = "".join([piece async for piece in self.inner.stream(system, user)])
            except ProviderError:
                if attempt == self.attempts:
                    raise
                await asyncio.sleep(self.backoff_s * attempt)
                continue
            self.directory.mkdir(parents=True, exist_ok=True)
            data = {"model": self.name, "reply": reply}
            path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
            return reply
        raise AssertionError("unreachable")

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        yield await self.complete(system, user)
