"""Split at paragraphs, then sentences, then words, and pack the pieces up to a size limit."""

from __future__ import annotations

import re

from ragapi.chunking.base import Chunk, make_chunk, word_spans
from ragapi.data.models import Document

Span = tuple[int, int]

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])[\"')\u2019\u201d]*\s+(?=[\"'(\u2018\u201c]*[A-Z0-9])")
_BOUNDARIES = (_PARAGRAPH, _SENTENCE)


def _cut(text: str, span: Span, boundary: re.Pattern[str]) -> list[Span]:
    pieces: list[Span] = []
    start, end = span
    for match in boundary.finditer(text, start, end):
        pieces.append((start, match.start()))
        start = match.end()
    pieces.append((start, end))
    return [p for p in pieces if text[p[0] : p[1]].strip()]


def sentence_spans(text: str) -> list[Span]:
    """Sentences as positions in `text`, with paragraph breaks always ending one."""
    return [
        sentence
        for paragraph in _cut(text, (0, len(text)), _PARAGRAPH)
        for sentence in _cut(text, paragraph, _SENTENCE)
    ]


def split_span(text: str, span: Span, size: int, level: int = 0) -> list[Span]:
    """Pieces of `span` with at most `size` words, cut at the largest boundary that works."""
    words = word_spans(text, *span)
    if not words:
        return []
    if len(words) <= size:
        return [(words[0][0], words[-1][1])]
    if level == len(_BOUNDARIES):
        groups = [words[i : i + size] for i in range(0, len(words), size)]
        return [(g[0][0], g[-1][1]) for g in groups]

    packed: list[Span] = []
    counts: list[int] = []
    for part in _cut(text, span, _BOUNDARIES[level]):
        for piece in split_span(text, part, size, level + 1):
            count = len(word_spans(text, *piece))
            if packed and counts[-1] + count <= size:
                packed[-1] = (packed[-1][0], piece[1])
                counts[-1] += count
            else:
                packed.append(piece)
                counts.append(count)
    return packed


class RecursiveChunker:
    def __init__(self, size: int = 200) -> None:
        if size < 1:
            raise ValueError("chunk size must be positive")
        self.size = size
        self.name = f"recursive-{size}"

    def split(self, document: Document) -> list[Chunk]:
        spans = split_span(document.text, (0, len(document.text)), self.size)
        return [make_chunk(document, n, span) for n, span in enumerate(spans)]
