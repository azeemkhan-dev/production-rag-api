"""Reproducible document subsets."""

from __future__ import annotations

import hashlib
from collections.abc import Collection

from ragapi.data.models import Corpus


def pick_documents(ids: Collection[str], size: int, seed: str) -> list[str]:
    """Choose `size` ids by hashing them with the seed.

    Hash order doesn't depend on file order or on the Python version, and a smaller
    subset is always contained in a larger one with the same seed.
    """
    unique = set(ids)
    if not 0 < size <= len(unique):
        raise ValueError(f"cannot pick {size} documents out of {len(unique)}")
    return sorted(unique, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())[:size]


def restrict(corpus: Corpus, document_ids: Collection[str]) -> Corpus:
    """Keep only the given documents and the questions about them."""
    wanted = set(document_ids)
    missing = wanted - {d.id for d in corpus.documents}
    if missing:
        raise ValueError(f"{len(missing)} documents not in the corpus, e.g. {min(missing)!r}")
    return Corpus(
        tuple(d for d in corpus.documents if d.id in wanted),
        tuple(q for q in corpus.questions if q.document_id in wanted),
    )
