"""Find where a gold passage sits in its document.

Gold passages are stored as character spans, not chunk ids, so every chunking strategy
is scored against the same target.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    score: float  # share of the passage's words found in the span; 1.0 = same words in order

    def overlap(self, start: int, end: int) -> int:
        """Characters shared with [start, end)."""
        return max(0, min(self.end, end) - max(self.start, start))


def _words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    matches = list(_WORD.finditer(text))
    return [m.group().casefold() for m in matches], [m.span() for m in matches]


def find_passage(document: str, passage: str, min_score: float = 0.8) -> Span | None:
    """Locate `passage` in `document`, ignoring case, punctuation and line breaks.

    If the exact words aren't there, take the window of the same length that shares the
    most words, and accept it only when it reaches `min_score`.
    """
    words, spans = _words(document)
    wanted, _ = _words(passage)
    size = len(wanted)
    if not size or not words:
        return None

    for i in range(len(words) - size + 1):
        if words[i] == wanted[0] and words[i : i + size] == wanted:
            return Span(spans[i][0], spans[i + size - 1][1], 1.0)

    size = min(size, len(words))
    need = Counter(wanted)
    have: Counter[str] = Counter()
    shared = best = best_start = 0
    for i, word in enumerate(words):
        have[word] += 1
        shared += have[word] <= need[word]
        if i >= size:
            old = words[i - size]
            shared -= have[old] <= need[old]
            have[old] -= 1
        if i >= size - 1 and shared > best:
            best, best_start = shared, i - size + 1

    # Words can all match in a different order; keep 1.0 for true matches only.
    score = min(best / len(wanted), 0.99)
    if score < min_score:
        return None
    return Span(spans[best_start][0], spans[best_start + size - 1][1], score)
