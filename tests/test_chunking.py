from __future__ import annotations

import pytest

from ragapi.chunking import (
    Chunker,
    FixedChunker,
    RecursiveChunker,
    SmallToBigChunker,
    default_chunkers,
)
from ragapi.data.models import Document

SENTENCE = "The river rose by two metres on day {}. "
TEXT = "Flood Report\n\n" + "\n\n".join(
    "".join(SENTENCE.format(p * 10 + s) for s in range(9)) for p in range(8)
)
DOC = Document("d", "News", TEXT)


@pytest.mark.parametrize("chunker", default_chunkers(), ids=lambda c: c.name)
def test_every_word_is_covered_and_positions_match(chunker: Chunker) -> None:
    chunks = chunker.split(DOC)
    covered: set[int] = set()
    for chunk in chunks:
        assert chunk.text == TEXT[chunk.start : chunk.end]
        assert chunk.context == TEXT[chunk.context_start : chunk.context_end]
        assert chunk.context_start <= chunk.start < chunk.end <= chunk.context_end
        covered.update(range(chunk.start, chunk.end))
    assert all(i in covered for i, char in enumerate(TEXT) if not char.isspace())
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("chunker", default_chunkers(), ids=lambda c: c.name)
def test_empty_and_short_documents(chunker: Chunker) -> None:
    assert chunker.split(Document("e", "", " \n ")) == []
    assert [c.text for c in chunker.split(Document("s", "", " One line. "))] == ["One line."]


def test_fixed_windows_overlap_and_do_not_repeat_the_tail() -> None:
    text = " ".join(str(i) for i in range(10))
    chunks = FixedChunker(size=4, overlap=1).split(Document("n", "", text))
    assert [c.text for c in chunks] == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]


def test_recursive_respects_size_and_sentence_ends() -> None:
    chunks = RecursiveChunker(size=30).split(DOC)
    assert all(len(c.text.split()) <= 30 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_recursive_cuts_a_sentence_that_is_too_long() -> None:
    chunks = RecursiveChunker(size=5).split(Document("l", "", "word " * 12))
    assert [len(c.text.split()) for c in chunks] == [5, 5, 2]


def test_small_to_big_keeps_the_section_as_context() -> None:
    chunks = SmallToBigChunker(small=20, big=100).split(DOC)
    assert all(len(c.text.split()) <= 20 for c in chunks)
    assert all(len(c.context.split()) <= 100 for c in chunks)
    assert len({c.context for c in chunks}) < len(chunks)


def test_bad_sizes_are_rejected() -> None:
    with pytest.raises(ValueError):
        FixedChunker(size=10, overlap=10)
    with pytest.raises(ValueError):
        RecursiveChunker(size=0)
    with pytest.raises(ValueError):
        SmallToBigChunker(small=100, big=100)
