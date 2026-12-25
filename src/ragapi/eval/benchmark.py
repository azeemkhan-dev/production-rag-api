"""Retrieval benchmark: three chunkers x three search modes.

    python -m ragapi.eval.benchmark

Vectors are cached in data/cache in small shards, so an interrupted run carries on
where it stopped.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, get_args

import numpy as np
from qdrant_client import QdrantClient

from ragapi.chunking import default_chunkers
from ragapi.data.models import Question
from ragapi.data.repliqa import load_repliqa
from ragapi.data.subset import restrict
from ragapi.eval.retrieval import RetrievalScores, score_ranking
from ragapi.retrieval.embeddings import CachedEmbedder, Embedder, FastEmbedder
from ragapi.retrieval.index import HybridIndex, Mode
from ragapi.settings import Settings

METRICS = [f.name for f in fields(RetrievalScores)]


def paired_interval(
    a: Sequence[float], b: Sequence[float], groups: Sequence[str], samples: int = 10_000
) -> tuple[float, float, float]:
    """Mean of a - b with a 95% bootstrap interval.

    Whole documents are resampled, because questions about one document aren't independent.
    """
    names = sorted(set(groups))
    place = {name: i for i, name in enumerate(names)}
    sums, counts = np.zeros(len(names)), np.zeros(len(names))
    for x, y, group in zip(a, b, groups, strict=True):
        sums[place[group]] += x - y
        counts[place[group]] += 1
    picks = np.random.default_rng(0).integers(0, len(names), size=(samples, len(names)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def evaluate(
    index: HybridIndex,
    questions: Sequence[Question],
    gold: dict[str, tuple[int, int]],
    vectors: Sequence[list[float]],
    mode: Mode,
) -> list[RetrievalScores]:
    scores = []
    for question, vector in zip(questions, vectors, strict=True):
        hits = index.search(question.text, k=10, mode=mode, query_vector=vector)
        scores.append(
            score_ranking([h.chunk for h in hits], question.document_id, gold[question.id])
        )
    return scores


def run(embedder: Embedder, data_dir: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus = restrict(load_repliqa(data_dir / "raw" / "repliqa_0.parquet"), manifest["documents"])
    gold = {q: (int(s), int(e)) for q, (s, e) in manifest["gold"].items()}
    questions = [q for q in corpus.questions if q.id in gold]
    print(f"{len(corpus.documents)} documents, {len(questions)} questions", flush=True)
    vectors = embedder.embed_queries([q.text for q in questions])

    rows: dict[str, list[RetrievalScores]] = {}
    chunk_counts: dict[str, int] = {}
    for chunker in default_chunkers():
        started = time.perf_counter()
        index = HybridIndex(QdrantClient(location=":memory:"), embedder, "bench")
        index.add([c for d in corpus.documents for c in chunker.split(d)])
        chunk_counts[chunker.name] = len(index)
        for mode in get_args(Mode):
            rows[f"{chunker.name}/{mode}"] = evaluate(index, questions, gold, vectors, mode)
        print(f"{chunker.name}: {time.perf_counter() - started:.0f} s", flush=True)
    groups = [q.document_id for q in questions]

    def compare(a: str, b: str) -> dict[str, Any]:
        out: dict[str, Any] = {"a": a, "b": b}
        for metric in ("recall_at_5", "ndcg_at_10"):
            out[metric] = paired_interval(
                [getattr(s, metric) for s in rows[a]], [getattr(s, metric) for s in rows[b]], groups
            )
        return out

    names = list(chunk_counts)
    return {
        "embedder": embedder.name,
        "questions": len(questions),
        "chunks": chunk_counts,
        "means": {
            name: {m: float(np.mean([asdict(s)[m] for s in scores])) for m in METRICS}
            for name, scores in rows.items()
        },
        "chunking": [
            compare(f"{names[i]}/hybrid", f"{names[j]}/hybrid") for i, j in ((1, 0), (2, 0), (2, 1))
        ],
        "modes": [
            compare(f"{n}/hybrid", f"{n}/{other}") for n in names for other in ("bm25", "dense")
        ],
    }


def main() -> None:
    settings = Settings()

    def progress(done: int, total: int) -> None:
        print(f"{time.strftime('%H:%M:%S')} embedded {done}/{total}", flush=True)

    embedder = CachedEmbedder(
        FastEmbedder(cache_dir=settings.data_dir / "models"),
        settings.data_dir / "cache",
        shard_size=128,
        on_progress=progress,
    )
    result = run(embedder, settings.data_dir, Path("evalsets/subset-200.json"))
    path = Path("results/retrieval.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["means"], indent=1))


if __name__ == "__main__":
    main()
