"""Search small chunks, but hand the model the larger section around the match."""

from __future__ import annotations

from ragapi.chunking.base import Chunk, make_chunk
from ragapi.chunking.recursive import split_span
from ragapi.data.models import Document


class SmallToBigChunker:
    def __init__(self, small: int = 60, big: int = 200) -> None:
        if not 0 < small < big:
            raise ValueError("the small size must be positive and below the big size")
        self.small = small
        self.big = big
        self.name = f"small-to-big-{small}-{big}"

    def split(self, document: Document) -> list[Chunk]:
        text = document.text
        chunks: list[Chunk] = []
        for section in split_span(text, (0, len(text)), self.big):
            for span in split_span(text, section, self.small):
                chunks.append(make_chunk(document, len(chunks), span, section))
        return chunks
