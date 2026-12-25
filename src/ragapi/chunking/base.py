"""Shared chunk type and helpers. Sizes are counted in words."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from ragapi.data.models import Document

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of a document.

    `start:end` is the text that is searched. `context_start:context_end` is the text
    given to the model; it is wider than the searched text only for small-to-big.
    """

    id: str
    document_id: str
    start: int
    end: int
    context_start: int
    context_end: int
    text: str
    context: str


class Chunker(Protocol):
    name: str

    def split(self, document: Document) -> list[Chunk]: ...


def word_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    stop = len(text) if end is None else end
    return [m.span() for m in _WORD.finditer(text, start, stop)]


def make_chunk(
    document: Document, number: int, span: tuple[int, int], context: tuple[int, int] | None = None
) -> Chunk:
    start, end = span
    context_start, context_end = context or span
    return Chunk(
        id=f"{document.id}#{number}",
        document_id=document.id,
        start=start,
        end=end,
        context_start=context_start,
        context_end=context_end,
        text=document.text[start:end],
        context=document.text[context_start:context_end],
    )
