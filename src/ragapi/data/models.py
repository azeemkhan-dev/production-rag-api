"""Plain records shared by the loader, the chunkers and the evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    topic: str
    text: str

    @property
    def title(self) -> str:
        """First non-empty line, which is the headline in RepLiQA documents."""
        return next((line.strip() for line in self.text.splitlines() if line.strip()), self.id)


@dataclass(frozen=True)
class Question:
    id: str
    document_id: str
    text: str
    answer: str
    long_answer: str
    answerable: bool


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    questions: tuple[Question, ...]
