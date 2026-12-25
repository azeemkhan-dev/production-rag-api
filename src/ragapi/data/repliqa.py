"""Loader for RepLiQA (Monteiro et al., 2024), CC BY 4.0.

https://huggingface.co/datasets/ServiceNow/repliqa

The file has one row per question, so each document's text repeats about five times.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from ragapi.data.models import Corpus, Document, Question

# The dataset writes this sentence in place of an answer when the document has none.
UNANSWERABLE = "The answer is not found in the document."

COLUMNS = [
    "document_id",
    "document_topic",
    "document_extracted",
    "question_id",
    "question",
    "answer",
    "long_answer",
]


def is_answerable(answer: str) -> bool:
    return answer.strip().rstrip(".").casefold() != UNANSWERABLE.rstrip(".").casefold()


def corpus_from_rows(rows: Iterable[Mapping[str, str | None]]) -> Corpus:
    documents: dict[str, Document] = {}
    questions: dict[str, Question] = {}
    for row in rows:
        doc_id = row["document_id"] or ""
        question_id = row["question_id"] or ""
        if not doc_id or not question_id:
            raise ValueError("row without a document_id or question_id")
        document = Document(doc_id, row["document_topic"] or "", row["document_extracted"] or "")
        if documents.setdefault(doc_id, document) != document:
            raise ValueError(f"document {doc_id!r} appears with two different texts")
        if question_id in questions:
            raise ValueError(f"duplicate question id {question_id!r}")
        answer = (row["answer"] or "").strip()
        questions[question_id] = Question(
            id=question_id,
            document_id=doc_id,
            text=(row["question"] or "").strip(),
            answer=answer,
            long_answer=(row["long_answer"] or "").strip(),
            answerable=is_answerable(answer),
        )
    return Corpus(tuple(documents.values()), tuple(questions.values()))


def load_repliqa(path: Path) -> Corpus:
    import pyarrow.parquet as pq  # only needed to read the raw file: pip install -e ".[data]"

    return corpus_from_rows(pq.read_table(path, columns=COLUMNS).to_pylist())
