"""Chunking strategies behind one interface."""

from ragapi.chunking.base import Chunk, Chunker
from ragapi.chunking.fixed import FixedChunker
from ragapi.chunking.recursive import RecursiveChunker
from ragapi.chunking.small_to_big import SmallToBigChunker

__all__ = [
    "Chunk",
    "Chunker",
    "FixedChunker",
    "RecursiveChunker",
    "SmallToBigChunker",
    "default_chunkers",
]


def default_chunkers() -> list[Chunker]:
    """The three setups compared in the benchmark."""
    return [FixedChunker(), RecursiveChunker(), SmallToBigChunker()]
