"""Check citation markers and find the sentence each one points to."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragapi.chunking import Chunk
from ragapi.chunking.recursive import sentence_spans
from ragapi.retrieval.text import tokenize

_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")
# The full stop of a title or an initial, as in "Dr. Ana B. Cole".
_NOT_AN_END = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|Gov|Sen|Rep|Gen|Rev|[A-Z])\.$")
# "Not just" and "not only" add something, so they don't count.
_NEGATION = re.compile(
    r"(?:\b(?:not?|never|none|nobody|nothing|neither|nor|without|cannot)|n['\u2019]t)\b"
    r"(?!\s+(?:just|only|merely|simply)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    number: int  # as shown in the answer, counted from 1 in reading order
    passage: int  # position of the passage in the search results, from 0
    document_id: str
    start: int
    end: int
    quote: str


def _sentences(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for start, end in sentence_spans(text):
        if spans and _NOT_AN_END.search(text[slice(*spans[-1])]):
            start = spans.pop()[0]
        spans.append((start, end))
    return spans


def _best_sentence(claim: str, chunk: Chunk) -> tuple[int, int]:
    wanted = set(tokenize(claim))
    spans = _sentences(chunk.context) or [(0, len(chunk.context))]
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


def _supports(claim: str, wanted: set[str], chunk: Chunk, min_share: float) -> bool:
    found = set(tokenize(chunk.context))
    if len(wanted & found) < min_share * len(wanted):
        return False
    if any(word not in found for word in wanted if any(c.isdigit() for c in word)):
        return False
    # "Paid" and "never paid" share their words, so compare the negation as well.
    start, end = _best_sentence(claim, chunk)
    source = chunk.context[start:end]
    return bool(_NEGATION.search(claim)) == bool(_NEGATION.search(source))


def add_missing(text: str, passages: Sequence[Chunk], min_share: float = 0.7) -> str | None:
    """Add a marker to every sentence that came without a valid one.

    Models sometimes give a right answer and forget to cite it. Such a sentence gets the
    passage that holds most of its words, at least `min_share` of them and every number,
    if the closest sentence there agrees on whether something did or did not happen. When
    one sentence has no such passage, the result is None, so nothing unsourced is shown.

    Markers the model wrote itself are kept. This compares words, not meaning.
    """
    # Blank the markers without moving anything, so "Text. [1] More" splits after "Text."
    plain = _MARKER.sub(lambda m: " " * len(m.group()), text)
    spans = _sentences(plain)
    cited: set[int] = set()
    for match in _MARKER.finditer(text):
        if any(0 < int(n) <= len(passages) for n in match.group(1).split(",")):
            cited.add(sum(start <= match.start() for start, _ in spans) - 1)
    out: list[str] = []
    position = 0
    for number, (start, end) in enumerate(spans):
        claim = plain[start:end]
        wanted = set(tokenize(claim)) - {"yes"}
        if number in cited or not wanted:
            continue
        shares = [len(wanted & set(tokenize(p.context))) for p in passages]
        order = sorted(range(len(passages)), key=lambda i: -shares[i])
        source = next((i for i in order if _supports(claim, wanted, passages[i], min_share)), None)
        if source is None:
            return None
        out.append(f"{text[position:end]} [{source + 1}]")
        position = end
    return "".join(out) + text[position:] or None
