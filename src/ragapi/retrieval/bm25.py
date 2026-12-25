"""Okapi BM25 over an in-memory inverted index that supports removal."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from ragapi.retrieval.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._terms: dict[str, Counter[str]] = {}
        self._length: dict[str, int] = {}
        self._postings: dict[str, dict[str, int]] = {}
        self._total = 0

    def __len__(self) -> int:
        return len(self._terms)

    def add(self, item_id: str, text: str) -> None:
        if item_id in self._terms:
            raise ValueError(f"duplicate id {item_id!r}")
        terms = Counter(tokenize(text))
        self._terms[item_id] = terms
        self._length[item_id] = terms.total()
        self._total += terms.total()
        for term, count in terms.items():
            self._postings.setdefault(term, {})[item_id] = count

    def remove(self, item_ids: Iterable[str]) -> None:
        for item_id in item_ids:
            terms = self._terms.pop(item_id, None)
            if terms is None:
                continue
            self._total -= self._length.pop(item_id)
            for term in terms:
                postings = self._postings[term]
                del postings[item_id]
                if not postings:
                    del self._postings[term]

    def _idf(self, matches: int) -> float:
        """Lucene's form, which stays positive for very common terms."""
        return math.log(1 + (len(self) - matches + 0.5) / (matches + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self._total:
            return []
        average = self._total / len(self)
        scores: dict[str, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            postings = self._postings.get(term, {})
            idf = self._idf(len(postings))
            for item_id, count in postings.items():
                norm = self.k1 * (1 - self.b + self.b * self._length[item_id] / average)
                scores[item_id] += idf * count * (self.k1 + 1) / (count + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
