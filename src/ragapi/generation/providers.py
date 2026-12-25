"""Model providers. Each one streams plain text for a system and a user prompt."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Protocol

from ragapi.generation.prompts import NO_ANSWER
from ragapi.retrieval.text import tokenize


class ProviderError(RuntimeError):
    """The model could not be reached or returned nothing usable."""


class Provider(Protocol):
    name: str

    def stream(self, system: str, user: str) -> AsyncIterator[str]: ...


class GeminiProvider:
    def __init__(self, model: str, api_key: str) -> None:
        from google import genai

        self.name = model
        self._client = genai.Client(api_key=api_key)

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        from google.genai import errors, types

        config = types.GenerateContentConfig(system_instruction=system, temperature=0)
        try:
            chunks = await self._client.aio.models.generate_content_stream(
                model=self.name, contents=user, config=config
            )
            async for chunk in chunks:
                if chunk.text:
                    yield chunk.text
        except errors.APIError as error:
            raise ProviderError(f"model request failed with status {error.code}") from error


class ExtractiveProvider:
    """Answers with the passage sentence that shares the most words with the question.

    It needs no key and always gives the same answer, so tests and CI use it.
    """

    name = "extractive"

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        question = set(tokenize(user.rsplit("Question:", 1)[-1]))
        best, best_score = "", 0.0
        for number, passage in re.findall(r"(?s)<passage id=\"(\d+)\">\n(.*?)\n</passage>", user):
            for sentence in re.split(r"(?<=[.!?])\s+", passage):
                shared = len(question & set(tokenize(sentence))) / max(len(question), 1)
                if shared > best_score:
                    best, best_score = f"{' '.join(sentence.split())} [{number}]", shared
        if best_score < 0.5:
            yield NO_ANSWER
            return
        for word in re.findall(r"\S+\s*", best):
            yield word
