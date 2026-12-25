from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from ragapi.chunking import Chunk, FixedChunker, SmallToBigChunker
from ragapi.data.models import Document
from ragapi.eval.retrieval import score_ranking
from ragapi.retrieval.bm25 import BM25Index
from ragapi.retrieval.embeddings import CachedEmbedder, HashEmbedder
from ragapi.retrieval.fusion import reciprocal_rank_fusion
from ragapi.retrieval.index import HybridIndex, Mode

DOCS = [
    Document("river", "", "The river flooded the old market after three days of rain."),
    Document("bakery", "", "A bakery on Hill Street won a prize for its rye bread."),
    Document("train", "", "The night train to Lisbon returns in spring with new sleeper cars."),
]


def build(client: QdrantClient | None = None) -> HybridIndex:
    index = HybridIndex(client or QdrantClient(location=":memory:"), HashEmbedder(), "test")
    if not len(index):
        index.add([c for d in DOCS for c in FixedChunker().split(d)])
    return index


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_finds_the_right_document(mode: Mode) -> None:
    hits = build().search("Which bakery won a prize?", k=1, mode=mode)
    assert [h.chunk.document_id for h in hits] == ["bakery"]
    assert (hits[0].bm25_rank is None) == (mode == "dense")
    assert (hits[0].dense_rank is None) == (mode == "bm25")


def test_deleted_document_is_gone_from_both_searches() -> None:
    index = build()
    assert index.delete_document("bakery") == 1
    assert index.delete_document("bakery") == 0
    for mode in ("bm25", "dense"):
        hits = index.search("bakery prize rye bread", k=3, mode=mode)
        assert "bakery" not in {h.chunk.document_id for h in hits}


def test_index_is_rebuilt_from_qdrant() -> None:
    client = QdrantClient(location=":memory:")
    first = build(client)
    second = HybridIndex(client, HashEmbedder(), "test")
    assert second.chunks == first.chunks
    assert second.search("night train")[0].chunk.document_id == "train"


def test_duplicate_chunks_are_rejected() -> None:
    index = build()
    with pytest.raises(ValueError, match="duplicate"):
        index.add(FixedChunker().split(DOCS[0]))


def test_chunks_with_the_same_context_are_returned_once() -> None:
    text = " ".join(f"The river rose again on day {i}." for i in range(20))
    index = HybridIndex(QdrantClient(location=":memory:"), HashEmbedder(), "test")
    index.add(SmallToBigChunker(small=10, big=70).split(Document("d", "", text)))
    contexts = [h.chunk.context for h in index.search("river day", k=5)]
    assert len(contexts) == len(set(contexts)) == 2


def test_bm25_remove_restores_the_scores() -> None:
    index = BM25Index()
    index.add("a", "red apple pie")
    index.add("b", "green apple")
    before = index.search("apple pie")
    index.add("c", "apple apple apple")
    index.remove(["c", "missing"])
    assert index.search("apple pie") == before
    assert BM25Index().search("apple") == []


def test_rrf_prefers_items_found_by_both() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert [i for i, _ in fused] == ["b", "a", "c"]


def test_embedding_cache_is_reused(tmp_path: Path) -> None:
    texts = [d.text for d in DOCS]
    first = CachedEmbedder(HashEmbedder(), tmp_path, shard_size=2)
    vectors = first.embed_documents(texts)
    second = CachedEmbedder(HashEmbedder(), tmp_path, shard_size=2)
    assert second.embed_documents(texts) == vectors
    assert (first.embedded_shards, second.embedded_shards, second.cached_shards) == (2, 0, 2)


def chunk(start: int, end: int, doc: str = "d") -> Chunk:
    return Chunk(f"{doc}#{start}", doc, start, end, start, end, "x", "one two")


def test_scores_reward_new_coverage_only() -> None:
    full = score_ranking([chunk(0, 100)], "d", (10, 20))
    assert (full.hit_at_5, full.recall_at_5, full.mrr_at_10, full.ndcg_at_10) == (1, 1, 1, 1)
    halves = score_ranking([chunk(0, 15), chunk(0, 15), chunk(15, 30)], "d", (10, 20))
    assert halves.recall_at_5 == 1.0
    assert halves.ndcg_at_10 == pytest.approx(0.5 + 0.5 / 2)
    assert halves.context_words == 6


def test_wrong_document_and_low_ranks_do_not_count_in_top_5() -> None:
    wrong = [chunk(0, 100, "other")] * 5
    late = score_ranking([*wrong, chunk(0, 100)], "d", (10, 20))
    assert (late.hit_at_5, late.recall_at_5) == (0.0, 0.0)
    assert late.mrr_at_10 == pytest.approx(1 / 6)
