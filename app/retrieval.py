"""What a caller may read: a filtered vector search, then a re-check from metadata.

Decision: the role filter runs inside the Qdrant query (`must`, built in one place), and every
hit is checked again against the document's own labels before use.
Chunks are only for finding a document; the model is always given the whole document.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence, Set
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from app.domain import IndexedDocument, Role
from app.policy import AccessPolicy

logger = logging.getLogger(__name__)

ROLES_KEY = "allowed_roles"

CHUNKS_PER_DOCUMENT = 4  # spare chunk hits, so one long document cannot crowd out the rest


class Embedder(ABC):
    """Turns text into vectors.

    Why an interface: tests use a deterministic fake that needs no download.
    """

    dimension: int

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""


class FastEmbedEmbedder(Embedder):
    """fastembed reading the model from `cache_dir`, baked into the image (no runtime download)."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self.dimension = self._model.embedding_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(list(texts))]


@dataclass(frozen=True)
class IndexEntry:
    """One chunk to index; `text` is embedded and never stored in Qdrant."""

    doc_id: str
    chunk_no: int
    text: str
    allowed_roles: frozenset[Role]


class VectorIndex:
    """Qdrant collection of vectors with `doc_id`, `chunk_no` and `allowed_roles` only."""

    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self._client = client
        self._collection = collection
        self._embedder = embedder

    def rebuild(self, entries: Sequence[IndexEntry]) -> None:
        """Drop and recreate the collection, so a stale payload never survives a restart."""
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)

        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(
                size=self._embedder.dimension, distance=models.Distance.COSINE
            ),
        )
        self._client.create_payload_index(
            self._collection, field_name=ROLES_KEY, field_schema=models.PayloadSchemaType.KEYWORD
        )
        if not entries:
            return

        vectors = self._embedder.embed([entry.text for entry in entries])
        points = [
            # No text and no title: Qdrant holds only what the filter and the lookup use.
            models.PointStruct(
                id=number,
                vector=vector,
                payload={
                    "doc_id": entry.doc_id,
                    "chunk_no": entry.chunk_no,
                    ROLES_KEY: sorted(entry.allowed_roles),
                },
            )
            for number, (entry, vector) in enumerate(zip(entries, vectors, strict=True))
        ]
        self._client.upsert(self._collection, points=points, wait=True)

    def search(self, question: str, roles: Set[Role], limit: int) -> list[tuple[str, float]]:
        """(doc id, score) of chunks the roles may read, best first; always through the filter."""
        response = self._client.query_points(
            self._collection,
            query=self._embedder.embed([question])[0],
            query_filter=self._role_filter(roles),
            limit=limit,
            with_payload=["doc_id"],
        )
        # A point without a payload names no document, so there is nothing to show for it.
        return [
            (point.payload["doc_id"], point.score) for point in response.points if point.payload
        ]

    def _role_filter(self, roles: Set[Role]) -> models.Filter:
        """The only place the access filter is built; always `must`, never `should`."""
        condition = models.FieldCondition(key=ROLES_KEY, match=models.MatchAny(any=sorted(roles)))
        return models.Filter(must=[condition])


class DocumentStore:
    """In-memory home of document text and titles; the vector index holds neither."""

    def __init__(self) -> None:
        self._documents: dict[str, IndexedDocument] = {}

    def add(self, doc: IndexedDocument) -> None:
        self._documents[doc.document.id] = doc

    def get(self, doc_id: str) -> IndexedDocument | None:
        return self._documents.get(doc_id)


class Retriever:
    """Search, best chunk per document, re-check access, apply the floor, keep the top k.

    The floor (dense cosine) trims weak hits but does not separate off-topic questions from
    real ones: their scores overlap. Whether the documents answer is decided by the model.
    """

    def __init__(
        self,
        index: VectorIndex,
        store: DocumentStore,
        policy: AccessPolicy,
        top_k: int,
        relevance_floor: float,
    ) -> None:
        self._index = index
        self._store = store
        self._policy = policy
        self._top_k = top_k
        self._relevance_floor = relevance_floor

    def retrieve(self, question: str, roles: Set[Role]) -> list[IndexedDocument]:
        """Readable documents, best first; empty is the normal "nothing accessible" case."""
        ranked = self._ranked(question, roles)
        kept = [indexed for indexed, score in ranked if score >= self._relevance_floor]

        return kept[: self._top_k]

    def scores(self, question: str, roles: Set[Role]) -> dict[str, float]:
        """Best chunk score per readable document, best first, before the floor and the cut.

        Public so the evaluation can calibrate the floor on exactly what retrieval sees.
        """
        return {indexed.document.id: score for indexed, score in self._ranked(question, roles)}

    def _ranked(self, question: str, roles: Set[Role]) -> list[tuple[IndexedDocument, float]]:
        """Readable documents with the score of their best chunk, best first."""
        best: dict[str, float] = {}
        for doc_id, score in self._index.search(question, roles, self._top_k * CHUNKS_PER_DOCUMENT):
            best.setdefault(doc_id, score)  # hits come best first

        found = [(self._readable(doc_id, roles), score) for doc_id, score in best.items()]
        return [(indexed, score) for indexed, score in found if indexed is not None]

    def _readable(self, doc_id: str, roles: Set[Role]) -> IndexedDocument | None:
        """The document, if the caller may read it; the only way a document leaves the store.

        Recomputed from the document's labels; a disagreement with the index is a bug, logged.
        """
        indexed = self._store.get(doc_id)

        if indexed is None or not self._policy.can_read(roles, indexed.document):
            logger.error("Index returned %s, which the caller may not read; dropped", doc_id)
            return None

        return indexed
