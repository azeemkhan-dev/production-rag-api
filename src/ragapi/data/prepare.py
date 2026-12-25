"""Write the evaluation subset: `python -m ragapi.data.prepare`.

The output holds ids and character positions only, never dataset text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragapi.data.gold import find_passage
from ragapi.data.models import Corpus
from ragapi.data.repliqa import load_repliqa
from ragapi.data.subset import pick_documents, restrict
from ragapi.settings import Settings


def build_manifest(corpus: Corpus, size: int, seed: str) -> dict[str, Any]:
    ids = pick_documents([d.id for d in corpus.documents], size, seed)
    subset = restrict(corpus, ids)
    texts = {d.id: d.text for d in subset.documents}
    gold: dict[str, list[int]] = {}
    not_located: list[str] = []
    unanswerable: list[str] = []
    for question in subset.questions:
        if not question.answerable:
            unanswerable.append(question.id)
            continue
        span = find_passage(texts[question.document_id], question.long_answer)
        if span is None:
            not_located.append(question.id)
        else:
            gold[question.id] = [span.start, span.end]
    return {
        "source": "ServiceNow/repliqa, split repliqa_0 (CC BY 4.0)",
        "seed": seed,
        "documents": sorted(ids),
        "gold": dict(sorted(gold.items())),
        "gold_not_located": sorted(not_located),
        "unanswerable": sorted(unanswerable),
    }


def main() -> None:
    settings = Settings()
    corpus = load_repliqa(settings.data_dir / "raw" / "repliqa_0.parquet")
    manifest = build_manifest(corpus, settings.subset_size, settings.subset_seed)
    path = Path("evalsets") / f"subset-{settings.subset_size}.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(
        f"{path}: {len(manifest['documents'])} documents, {len(manifest['gold'])} gold passages, "
        f"{len(manifest['gold_not_located'])} not located, "
        f"{len(manifest['unanswerable'])} unanswerable"
    )


if __name__ == "__main__":
    main()
