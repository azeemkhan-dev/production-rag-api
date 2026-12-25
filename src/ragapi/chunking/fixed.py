"""Fixed windows of words with overlap: the simple baseline."""

from __future__ import annotations

from ragapi.chunking.base import Chunk, make_chunk, word_spans
from ragapi.data.models import Document


class FixedChunker:
    def __init__(self, size: int = 200, overlap: int = 40) -> None:
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than the chunk size")
        self.size = size
        self.overlap = overlap
        self.name = f"fixed-{size}-{overlap}"

    def split(self, document: Document) -> list[Chunk]:
        words = word_spans(document.text)
        chunks: list[Chunk] = []
        for first in range(0, len(words), self.size - self.overlap):
            window = words[first : first + self.size]
            chunks.append(make_chunk(document, len(chunks), (window[0][0], window[-1][1])))
            if first + self.size >= len(words):
                break
        return chunks
