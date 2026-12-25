"""Search quality gate for CI: `python -m ragapi.eval.gate`.

Runs the real embedding model on 20 frozen documents and fails when search gets worse
than the stored baseline. `--write-baseline` accepts the current scores instead, and
`--freeze` rebuilds the documents from the full dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from qdrant_client import QdrantClient

from ragapi.chunking import SmallToBigChunker
from ragapi.data.models import Document
from ragapi.data.repliqa import load_repliqa
from ragapi.data.subset import pick_documents, restrict
from ragapi.eval.retrieval import score_ranking
from ragapi.retrieval.embeddings import Embedder, FastEmbedder
from ragapi.retrieval.index import HybridIndex
from ragapi.settings import Settings

MINI = Path("evalsets/mini.json")
BASELINE = Path("evalsets/mini-baseline.json")
METRICS = ("recall_at_5", "ndcg_at_10")
TOLERANCE = 0.005  # room for rounding differences between processors


def freeze(data_dir: Path) -> dict[str, Any]:
    manifest = json.loads(Path("evalsets/subset-200.json").read_text(encoding="utf-8"))
    ids = pick_documents(manifest["documents"], 20, "mini")
    corpus = restrict(load_repliqa(data_dir / "raw" / "repliqa_0.parquet"), ids)
    located = {q.id: q for q in corpus.questions if q.id in manifest["gold"]}
    return {
        "source": "ServiceNow/repliqa, split repliqa_0, Monteiro et al. 2024, CC BY 4.0. "
        "Texts are unchanged; positions of the supporting passages were added.",
        "documents": [{"id": d.id, "topic": d.topic, "text": d.text} for d in corpus.documents],
        "questions": [
            {
                "id": i,
                "document_id": located[i].document_id,
                "text": located[i].text,
                "gold": manifest["gold"][i],
            }
            for i in pick_documents(located, 60, "mini")
        ],
    }


def measure(mini: dict[str, Any], embedder: Embedder) -> dict[str, float]:
    chunker = SmallToBigChunker()
    index = HybridIndex(QdrantClient(location=":memory:"), embedder, "gate")
    index.add([c for d in mini["documents"] for c in chunker.split(Document(**d))])
    scores = []
    for question in mini["questions"]:
        hits = index.search(question["text"], k=10)
        start, end = question["gold"]
        scores.append(score_ranking([h.chunk for h in hits], question["document_id"], (start, end)))
    return {m: round(mean(getattr(s, m) for s in scores), 4) for m in METRICS}


def failures(current: dict[str, float], baseline: dict[str, float]) -> list[str]:
    return [
        f"{m} fell from {baseline[m]:.4f} to {current[m]:.4f}"
        for m in METRICS
        if current[m] < baseline[m] - TOLERANCE
    ]


def _write(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(arguments: list[str]) -> int:
    data_dir = Settings().data_dir
    if "--freeze" in arguments:
        _write(MINI, freeze(data_dir))
    mini = json.loads(MINI.read_text(encoding="utf-8"))
    current = measure(mini, FastEmbedder(cache_dir=data_dir / "models"))
    print("current ", current)
    if "--write-baseline" in arguments:
        _write(BASELINE, current)
        return 0
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    print("baseline", baseline)
    problems = failures(current, baseline)
    for line in problems:
        print("FAILED:", line)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
