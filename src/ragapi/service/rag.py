"""Search, answer, check citations, and manage documents."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from ragapi.cache.store import Cache
from ragapi.chunking import Chunker
from ragapi.data.models import Document
from ragapi.generation.citations import Citation, add_missing, resolve
from ragapi.generation.prompts import NO_ANSWER, SYSTEM, user_prompt
from ragapi.generation.providers import Provider
from ragapi.retrieval.embeddings import Embedder
from ragapi.retrieval.index import Hit, HybridIndex, Mode
from ragapi.service.documents import DocumentStore, content_id

NO_ANSWER_TEXT = "The documents don't answer this."


@dataclass
class Answer:
    answered: bool
    text: str
    citations: list[Citation]
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def finish(raw: str, hits: list[Hit]) -> Answer:
    """Turn model output into an answer. Text without one valid citation is not shown."""
    passages = [h.chunk for h in hits]
    if NO_ANSWER not in raw and (cited := add_missing(raw, passages)):
        text, citations = resolve(cited, passages)
        if citations:
            return Answer(True, text, citations, hits)
    return Answer(False, NO_ANSWER_TEXT, [], hits)


class RagService:
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        chunker: Chunker,
        provider: Provider,
        *,
        collection: str = "chunks",
        mode: Mode = "hybrid",
        top_k: int = 5,
        answer_timeout_s: float = 30.0,
        cache: Cache | None = None,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.chunker = chunker
        self.provider = provider
        self.mode = mode
        self.top_k = top_k
        self.answer_timeout_s = answer_timeout_s
        self.cache = cache
        self.store = DocumentStore(client, f"{collection}-documents")
        self.index = HybridIndex(client, embedder, collection)
        # Guards the in-memory index. Embedding happens outside it, so an upload doesn't
        # hold up searches while the model runs.
        self._lock = threading.Lock()
        self._writes = asyncio.Lock()

    @property
    def version(self) -> str:
        """Fingerprint of everything that decides what a search returns."""
        parts = [self.embedder.name, self.chunker.name, self.mode, *sorted(self.store.documents)]
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]

    # --- documents ----------------------------------------------------------------------

    async def add_documents(self, documents: Sequence[Document]) -> int:
        """Index documents that aren't stored yet and return how many were new."""
        async with self._writes:
            return await asyncio.to_thread(self._add, documents)

    def _add(self, documents: Sequence[Document]) -> int:
        fresh = {d.id: d for d in documents if d.id not in self.store.documents}
        chunks = [c for d in fresh.values() for c in self.chunker.split(d)]
        # A crash between the two writes can leave chunks without a document. Saving the
        # document last means a retry gets here again instead of being skipped.
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        with self._lock:
            for document_id in fresh:
                self.index.delete_document(document_id)
            self.index.add(chunks, vectors=vectors)
            for document in fresh.values():
                self.store.save(document)
        return len(fresh)

    async def add_text(self, text: str) -> tuple[Document, bool]:
        document = Document(content_id(text), "", text)
        created = await self.add_documents([document])
        return document, bool(created)

    async def delete_document(self, document_id: str) -> bool:
        async with self._writes:
            return await asyncio.to_thread(self._delete, document_id)

    def _delete(self, document_id: str) -> bool:
        with self._lock:
            if document_id not in self.store.documents:
                return False
            self.store.delete(document_id)
            self.index.delete_document(document_id)
            return True

    # --- questions ----------------------------------------------------------------------

    async def embed(self, question: str) -> list[float]:
        if self.cache and (known := await self.cache.get_vector(question, self.embedder.name)):
            return known
        vector = (await asyncio.to_thread(self.embedder.embed_queries, [question]))[0]
        if self.cache:
            await self.cache.set_vector(vector, question, self.embedder.name)
        return vector

    async def search(self, question: str, k: int | None = None) -> list[Hit]:
        vector = await self.embed(question)
        return await asyncio.to_thread(self._search, question, k or self.top_k, vector)

    def _search(self, question: str, k: int, vector: list[float]) -> list[Hit]:
        with self._lock:
            return self.index.search(question, k=k, mode=self.mode, query_vector=vector)

    async def answer(self, question: str) -> AsyncIterator[str | Answer]:
        """Yield pieces of text as they arrive, then the checked answer.

        The pieces carry the model's own citation numbers. Only the final answer has been
        checked, so clients should replace what they showed with it.
        """
        started = time.perf_counter()
        hits = await self.search(question)
        searched = time.perf_counter()
        raw = ""
        if hits:
            prompt = user_prompt(question, [h.chunk.context for h in hits])
            shown = 0
            async with asyncio.timeout(self.answer_timeout_s):
                async for piece in self.provider.stream(SYSTEM, prompt):
                    raw += piece
                    # Hold back anything that could still turn out to be the refusal.
                    if NO_ANSWER.startswith(raw.strip()[: len(NO_ANSWER)]):
                        continue
                    yield raw[shown:]
                    shown = len(raw)
        done = time.perf_counter()
        answer = finish(raw, hits)
        answer.timings_ms = {
            "search": round((searched - started) * 1000, 1),
            "generate": round((done - searched) * 1000, 1),
            "total": round((done - started) * 1000, 1),
        }
        yield answer
