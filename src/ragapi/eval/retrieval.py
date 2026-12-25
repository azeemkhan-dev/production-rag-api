"""Retrieval scores that don't depend on how documents were cut.

A result is judged by how much of the gold passage its text covers, so 60-word chunks
and 200-word chunks are held to the same standard.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ragapi.chunking import Chunk


@dataclass(frozen=True)
class RetrievalScores:
    hit_at_5: float  # one result alone covers at least half of the passage
    recall_at_5: float  # share of the passage covered by the first 5 results together
    mrr_at_10: float  # 1 / rank of the first result that covers at least half
    ndcg_at_10: float  # newly covered share, discounted by rank; 1.0 = all of it at rank 1
    context_words: int  # words handed to the model for the first 5 results


def score_ranking(
    contexts: Sequence[Chunk], document_id: str, gold: tuple[int, int]
) -> RetrievalScores:
    start, end = gold
    size = end - start
    if size <= 0:
        raise ValueError("empty gold passage")
    covered = bytearray(size)
    first_half: int | None = None
    recall_at_5 = ndcg = 0.0
    for rank, chunk in enumerate(contexts[:10], start=1):
        if chunk.document_id == document_id:
            low = max(chunk.context_start, start) - start
            high = min(chunk.context_end, end) - start
            if high > low:
                new = (high - low) - sum(covered[low:high])
                covered[low:high] = b"\x01" * (high - low)
                ndcg += new / size / math.log2(rank + 1)
                if first_half is None and (high - low) * 2 >= size:
                    first_half = rank
        if rank <= 5:
            recall_at_5 = sum(covered) / size
    return RetrievalScores(
        hit_at_5=float(first_half is not None and first_half <= 5),
        recall_at_5=recall_at_5,
        mrr_at_10=1 / first_half if first_half else 0.0,
        ndcg_at_10=ndcg,
        context_words=sum(len(c.context.split()) for c in contexts[:5]),
    )
