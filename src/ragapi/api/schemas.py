"""Request and response bodies."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ragapi.data.models import Document
from ragapi.retrieval.index import Hit
from ragapi.service.rag import Answer

QuestionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)
]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: QuestionText
    stream: bool = False


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: QuestionText
    limit: int = Field(default=5, ge=1, le=20)


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CitationOut(BaseModel):
    number: int
    document_id: str
    document: str
    start: int = Field(description="Character position of the quote in the document")
    end: int
    quote: str


class PassageOut(BaseModel):
    document_id: str
    document: str
    start: int
    end: int
    text: str
    word_rank: int | None = Field(description="Rank in the BM25 search, from 1")
    meaning_rank: int | None = Field(description="Rank in the vector search, from 1")
    score: float = Field(description="Reciprocal rank fusion score")
    used: bool = Field(description="Whether the answer cites this passage")


class RetrieveResponse(BaseModel):
    passages: list[PassageOut]


class QueryResponse(BaseModel):
    answered: bool
    answer: str
    citations: list[CitationOut]
    passages: list[PassageOut]
    cache: Literal["hit", "miss", "off"]
    timings_ms: dict[str, float]


class DocumentOut(BaseModel):
    id: str
    title: str
    words: int


class DocumentText(DocumentOut):
    text: str


def passages_out(
    hits: list[Hit], titles: dict[str, str], used: frozenset[int] = frozenset()
) -> list[PassageOut]:
    return [
        PassageOut(
            document_id=hit.chunk.document_id,
            document=titles.get(hit.chunk.document_id, hit.chunk.document_id),
            start=hit.chunk.context_start,
            end=hit.chunk.context_end,
            text=hit.chunk.context,
            word_rank=hit.bm25_rank,
            meaning_rank=hit.dense_rank,
            score=round(hit.score, 5),
            used=position in used,
        )
        for position, hit in enumerate(hits)
    ]


def query_out(
    answer: Answer, titles: dict[str, str], cache: Literal["miss", "off"]
) -> QueryResponse:
    return QueryResponse(
        answered=answer.answered,
        answer=answer.text,
        citations=[
            CitationOut(
                number=c.number,
                document_id=c.document_id,
                document=titles.get(c.document_id, c.document_id),
                start=c.start,
                end=c.end,
                quote=c.quote,
            )
            for c in answer.citations
        ],
        passages=passages_out(answer.hits, titles, frozenset(c.passage for c in answer.citations)),
        cache=cache,
        timings_ms=answer.timings_ms,
    )


def document_out(document: Document) -> DocumentOut:
    return DocumentOut(id=document.id, title=document.title, words=len(document.text.split()))
