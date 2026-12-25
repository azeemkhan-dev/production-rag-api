"""Hybrid index: BM25 in memory, vectors and chunk text in Qdrant, fused with RRF.

Qdrant is the only store. BM25 is rebuilt from the chunk text in Qdrant at startup, so
the two can't drift apart on disk.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from ragapi.chunking import Chunk
from ragapi.retrieval.bm25 import BM25Index
from ragapi.retrieval.embeddings import Embedder
from ragapi.retrieval.fusion import reciprocal_rank_fusion

Mode = Literal["bm25", "dense", "hybrid"]

_NAMESPACE = uuid.UUID("6f1c1f0e-3f0b-4f57-9d5f-0d6a5b1f7c11")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class HybridIndex:
    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.bm25 = BM25Index()
        self.chunks: dict[str, Chunk] = {}
        if client.collection_exists(collection):
            self._load()
        else:
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=embedder.dim, distance=models.Distance.COSINE
                ),
            )

    def _load(self) -> None:
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=512, offset=offset, with_payload=True
            )
            for point in points:
                self._remember(Chunk(**(point.payload or {})))
            if offset is None:
                return

    def _remember(self, chunk: Chunk) -> None:
        self.bm25.add(chunk.id, chunk.text)
        self.chunks[chunk.id] = chunk

    def __len__(self) -> int:
        return len(self.chunks)

    def add(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 256,
        vectors: list[list[float]] | None = None,
    ) -> None:
        known = [c.id for c in chunks if c.id in self.chunks]
        if known or len({c.id for c in chunks}) != len(chunks):
            raise ValueError(f"duplicate chunk ids, e.g. {(known or ['in this batch'])[0]!r}")
        if vectors is None:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
        for start in range(0, len(chunks), batch_size):
            batch = slice(start, start + batch_size)
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=_point_id(c.id), vector=v, payload=asdict(c))
                    for c, v in zip(chunks[batch], vectors[batch], strict=True)
                ],
            )
        for chunk in chunks:
            self._remember(chunk)

    def delete_document(self, document_id: str) -> int:
        """Remove a document's chunks and return how many there were."""
        ids = [c.id for c in self.chunks.values() if c.document_id == document_id]
        if ids:
            self.client.delete(
                self.collection, models.PointIdsList(points=[_point_id(i) for i in ids])
            )
            self.bm25.remove(ids)
            for chunk_id in ids:
                del self.chunks[chunk_id]
        return len(ids)

    def search(
        self,
        query: str,
        k: int = 5,
        mode: Mode = "hybrid",
        depth: int = 50,
        query_vector: list[float] | None = None,
    ) -> list[Hit]:
        """Best `k` chunks. Chunks that share the same context are returned once."""
        rankings: dict[str, list[str]] = {}
        if mode != "dense":
            rankings["bm25"] = [i for i, _ in self.bm25.search(query, depth)]
        if mode != "bm25":
            vector = query_vector or self.embedder.embed_queries([query])[0]
            found = self.client.query_points(self.collection, query=vector, limit=depth)
            ids = [str((p.payload or {})["id"]) for p in found.points]
            rankings["dense"] = [i for i in ids if i in self.chunks]
        ranks = {
            name: {chunk_id: rank for rank, chunk_id in enumerate(ranking, start=1)}
            for name, ranking in rankings.items()
        }
        hits: list[Hit] = []
        seen: set[tuple[str, int, int]] = set()
        for chunk_id, score in reciprocal_rank_fusion(list(rankings.values())):
            chunk = self.chunks[chunk_id]
            section = (chunk.document_id, chunk.context_start, chunk.context_end)
            if section in seen:
                continue
            seen.add(section)
            hits.append(
                Hit(
                    chunk=chunk,
                    score=score,
                    bm25_rank=ranks.get("bm25", {}).get(chunk_id),
                    dense_rank=ranks.get("dense", {}).get(chunk_id),
                )
            )
            if len(hits) == k:
                break
        return hits
