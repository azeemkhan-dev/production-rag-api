from __future__ import annotations

import pytest

from ragapi.data.gold import find_passage
from ragapi.data.models import Document
from ragapi.data.prepare import build_manifest
from ragapi.data.repliqa import UNANSWERABLE, corpus_from_rows
from ragapi.data.subset import pick_documents, restrict

DOC = (
    "Bridge Reopens\n\nThe old bridge reopened on Monday. Repairs took\nnine months and cost more."
)


def row(doc: str, q: int, answer: str = "Monday", text: str = DOC) -> dict[str, str | None]:
    return {
        "document_id": doc,
        "document_topic": "News",
        "document_extracted": text,
        "question_id": f"{doc}-q{q}",
        "question": "When?",
        "answer": answer,
        "long_answer": "",
    }


def test_rows_become_unique_documents_and_questions() -> None:
    corpus = corpus_from_rows([row("a", 1), row("a", 2, UNANSWERABLE), row("b", 1)])
    assert [d.id for d in corpus.documents] == ["a", "b"]
    assert [q.answerable for q in corpus.questions] == [True, False, True]
    assert corpus.documents[0].title == "Bridge Reopens"


def test_conflicting_or_duplicate_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="two different texts"):
        corpus_from_rows([row("a", 1), row("a", 2, text="other")])
    with pytest.raises(ValueError, match="duplicate question"):
        corpus_from_rows([row("a", 1), row("a", 1)])


def test_title_falls_back_to_id() -> None:
    assert Document("x", "", " \n").title == "x"


def test_subset_is_stable_and_nested() -> None:
    ids = [f"doc{i}" for i in range(50)]
    ten = pick_documents(ids, 10, "seed")
    assert ten == pick_documents(list(reversed(ids)), 10, "seed")
    assert ten == pick_documents(ids, 20, "seed")[:10]
    assert ten != pick_documents(ids, 10, "other")
    with pytest.raises(ValueError):
        pick_documents(ids, 51, "seed")


def test_restrict_keeps_matching_questions() -> None:
    corpus = corpus_from_rows([row("a", 1), row("b", 1)])
    small = restrict(corpus, ["b"])
    assert [q.id for q in small.questions] == ["b-q1"]
    with pytest.raises(ValueError, match="not in the corpus"):
        restrict(corpus, ["zzz"])


def test_passage_found_across_line_break_case_and_punctuation() -> None:
    span = find_passage(DOC, "repairs took nine months")
    assert span is not None and span.score == 1.0
    assert DOC[span.start : span.end] == "Repairs took\nnine months"


def test_reworded_passage_is_found_with_a_lower_score() -> None:
    span = find_passage(DOC, "The old bridge was reopened on Monday", min_score=0.8)
    assert span is not None and 0.8 <= span.score < 1.0
    assert "bridge reopened on Monday" in DOC[span.start : span.end]


def test_unrelated_or_empty_passage_is_not_found() -> None:
    assert find_passage(DOC, "Penguins live in the southern ocean") is None
    assert find_passage(DOC, "") is None
    assert find_passage("", "bridge") is None


def test_same_words_in_another_order_do_not_score_one() -> None:
    span = find_passage("alpha beta gamma", "gamma beta alpha")
    assert span is not None and span.score < 1.0


def test_span_overlap() -> None:
    span = find_passage("one two three", "two")
    assert span is not None
    assert span.overlap(0, 6) == 2
    assert span.overlap(7, 13) == 0


def test_manifest_splits_questions_three_ways() -> None:
    rows = [row("a", 1), row("a", 2, UNANSWERABLE), row("a", 3)]
    rows[0]["long_answer"] = "Repairs took nine months"
    rows[2]["long_answer"] = "Nothing like the document at all"
    manifest = build_manifest(corpus_from_rows(rows), 1, "seed")
    start, end = manifest["gold"]["a-q1"]
    assert DOC[start:end] == "Repairs took\nnine months"
    assert manifest["unanswerable"] == ["a-q2"]
    assert manifest["gold_not_located"] == ["a-q3"]


def test_long_first_line_is_cut_for_the_title() -> None:
    title = Document("x", "", "Title: Tides " + "and more " * 20).title
    assert title.startswith("Tides and") and title.endswith("\u2026") and len(title) <= 81
