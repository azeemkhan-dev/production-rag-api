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
        """First non-empty line. In some documents the first paragraph runs on from it."""
        line = next((line.strip() for line in self.text.splitlines() if line.strip()), self.id)
        line = line.removeprefix("Title: ")
        return line if len(line) <= 90 else line[:80].rsplit(" ", 1)[0] + "\u2026"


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
