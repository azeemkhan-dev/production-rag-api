"""Stored documents, kept in Qdrant beside the chunks so there is one database to run."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from ragapi.data.models import Document

_NAMESPACE = uuid.UUID("0a4d2f5e-93a5-4b43-8f7e-2f7f0f0a8b52")


def content_id(text: str) -> str:
    """Same text, same id: uploading a document twice can't create a second copy."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class DocumentStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection
        self.documents: dict[str, Document] = {}
        if not client.collection_exists(collection):
            # Qdrant wants a vector per point; documents are only ever read by id.
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT),
            )
            return
        offset: Any = None
        while True:
            points, offset = client.scroll(collection, limit=256, offset=offset, with_payload=True)
            for point in points:
                document = Document(**(point.payload or {}))
                self.documents[document.id] = document
            if offset is None:
                return

    def save(self, document: Document) -> None:
        payload = {"id": document.id, "topic": document.topic, "text": document.text}
        point = models.PointStruct(id=self._point(document.id), vector=[1.0], payload=payload)
        self.client.upsert(self.collection, points=[point])
        self.documents[document.id] = document

    def delete(self, document_id: str) -> None:
        self.client.delete(self.collection, models.PointIdsList(points=[self._point(document_id)]))
        self.documents.pop(document_id, None)

    @staticmethod
    def _point(document_id: str) -> str:
        return str(uuid.uuid5(_NAMESPACE, document_id))
