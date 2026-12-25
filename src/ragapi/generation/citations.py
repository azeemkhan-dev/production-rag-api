"""Check citation markers and find the sentence each one points to."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragapi.chunking import Chunk
from ragapi.chunking.recursive import sentence_spans
from ragapi.retrieval.text import tokenize

_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Citation:
    number: int  # as shown in the answer, counted from 1 in reading order
    passage: int  # position of the passage in the search results, from 0
    document_id: str
    start: int
    end: int
    quote: str


def _best_sentence(claim: str, chunk: Chunk) -> tuple[int, int]:
    wanted = set(tokenize(claim))
    spans = sentence_spans(chunk.context) or [(0, len(chunk.context))]
    return max(
        spans,
        key=lambda s: len(wanted & set(tokenize(chunk.context[s[0] : s[1]]))),
    )


def resolve(text: str, passages: Sequence[Chunk]) -> tuple[str, list[Citation]]:
    """Renumber markers in reading order and drop those that point to no passage."""
    citations: dict[int, Citation] = {}
    out: list[str] = []
    position = 0
    claim = ""
    for match in _MARKER.finditer(text):
        before = text[position : match.start()]
        out.append(before)
        if before.strip(" .,;"):
            claim = re.split(r"(?<=[.!?])\s+", before.strip())[-1]
        position = match.end()
        for raw in match.group(1).split(","):
            index = int(raw) - 1
            if not 0 <= index < len(passages):
                continue
            if index not in citations:
                chunk = passages[index]
                start, end = _best_sentence(claim, chunk)
                citations[index] = Citation(
                    number=len(citations) + 1,
                    passage=index,
                    document_id=chunk.document_id,
                    start=chunk.context_start + start,
                    end=chunk.context_start + end,
                    quote=chunk.context[start:end],
                )
            out.append(f" [{citations[index].number}]")
    out.append(text[position:])
    return "".join(out).strip(), list(citations.values())


def add_missing(text: str, passages: Sequence[Chunk], min_share: float = 0.7) -> str | None:
    """Add markers to an answer that came without any.

    Models sometimes give a right answer and forget to cite it. Each sentence gets the
    passage that holds most of its words. If a sentence has no passage with at least
    `min_share` of them, there is nothing to show as its source, so the result is None.
    """
    if _MARKER.search(text):
        return text
    words = [set(tokenize(p.context)) for p in passages]
    out: list[str] = []
    for start, end in sentence_spans(text):
        sentence = text[start:end].strip()
        wanted = set(tokenize(sentence))
        if not wanted or not words:
            return None
        shares = [len(wanted & found) / len(wanted) for found in words]
        best = max(range(len(shares)), key=shares.__getitem__)
        if shares[best] < min_share:
            return None
        out.append(f"{sentence} [{best + 1}]")
    return " ".join(out) or None
