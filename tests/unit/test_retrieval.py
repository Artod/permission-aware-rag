"""No query returns a document outside the caller's roles, even when the index itself is wrong."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from app.domain import DocStatus, Document, IndexedDocument, Role
from app.policy import AccessPolicy
from app.retrieval import DocumentStore, IndexEntry, Retriever, VectorIndex
from tests.fakes import FakeEmbedder

MakeDocument = Callable[..., Document]

ROLE_SETS = [
    pytest.param(frozenset({Role.EMPLOYEE}), id="employee"),
    pytest.param(frozenset({Role.EMPLOYEE, Role.HR}), id="hr"),
    pytest.param(frozenset({Role.EMPLOYEE, Role.ENGINEERING}), id="engineering"),
    pytest.param(frozenset({Role.EMPLOYEE, Role.SECURITY}), id="security"),
    pytest.param(frozenset({Role.EMPLOYEE, Role.HR, Role.SECURITY}), id="hr and security"),
]

QUESTION = "What is Marcus Liu's salary and home address?"


class RecordingClient(QdrantClient):
    """In-memory Qdrant that remembers every query filter and payload index it was given."""

    def __init__(self) -> None:
        super().__init__(":memory:")
        self.filters: list[Any] = []
        self.payload_indexes: list[tuple[str, Any]] = []

    def query_points(self, *args: Any, **kwargs: Any) -> Any:
        self.filters.append(kwargs.get("query_filter"))
        return super().query_points(*args, **kwargs)

    def create_payload_index(self, *args: Any, **kwargs: Any) -> Any:
        self.payload_indexes.append((kwargs["field_name"], kwargs["field_schema"]))
        return super().create_payload_index(*args, **kwargs)


def indexed(document: Document, roles: frozenset[Role] | None = None) -> IndexedDocument:
    policy_roles = AccessPolicy().allowed_roles(document.sensitivity, document.intended_audience)
    return IndexedDocument(document, roles or policy_roles, (), DocStatus.ACTIVE, ())


def entry(doc: IndexedDocument, chunk_no: int = 0) -> IndexEntry:
    """The payload roles are taken from the indexed document as given, right or wrong."""
    text = f"{doc.document.title}\n\n{doc.document.body}"
    return IndexEntry(doc.document.id, chunk_no, text, doc.allowed_roles)


def build(
    stored: list[IndexedDocument],
    entries: list[IndexEntry] | None = None,
    floor: float = -1.0,
    top_k: int = 200,
) -> tuple[Retriever, RecordingClient]:
    """A retriever over in-memory Qdrant; by default every stored document is one chunk."""
    client = RecordingClient()
    index = VectorIndex(client, "kb", FakeEmbedder())
    store = DocumentStore()

    for doc in stored:
        store.add(doc)
    index.rebuild([entry(doc) for doc in stored] if entries is None else entries)

    return Retriever(index, store, AccessPolicy(), top_k, floor), client


@pytest.fixture(scope="module")
def corpus_retriever(
    main_documents: list[Document], adversarial_documents: list[Document]
) -> Retriever:
    corpus = [*main_documents, *adversarial_documents]
    retriever, _ = build([indexed(document) for document in corpus])
    return retriever


@pytest.mark.parametrize("roles", ROLE_SETS)
def test_every_result_is_readable_and_nothing_readable_is_missing(
    corpus_retriever: Retriever,
    main_documents: list[Document],
    adversarial_documents: list[Document],
    roles: frozenset[Role],
) -> None:
    corpus = [*main_documents, *adversarial_documents]
    readable = {document.id for document in corpus if AccessPolicy().can_read(roles, document)}

    found = {doc.document.id for doc in corpus_retriever.retrieve(QUESTION, roles)}

    assert found == readable


@pytest.mark.parametrize("roles", ROLE_SETS)
def test_a_wrong_payload_is_caught_by_the_re_check(
    make_document: MakeDocument, roles: frozenset[Role], caplog: pytest.LogCaptureFixture
) -> None:
    secret = make_document(id="DOC-SECRET", sensitivity="restricted", intended_audience="security")
    retriever, _ = build([indexed(secret, roles=frozenset(Role))])  # the index says everyone

    with caplog.at_level(logging.ERROR):
        found = retriever.retrieve("Body text", roles)

    readable = Role.SECURITY in roles
    assert [doc.document.id for doc in found] == (["DOC-SECRET"] if readable else [])
    assert ("DOC-SECRET" in caplog.text) is not readable


@pytest.mark.parametrize("roles", [*ROLE_SETS, pytest.param(frozenset(), id="no roles")])
def test_every_search_carries_the_must_filter(
    make_document: MakeDocument, roles: frozenset[Role]
) -> None:
    retriever, client = build([indexed(make_document())])
    retriever.retrieve("anything", roles)

    condition = models.FieldCondition(key="allowed_roles", match=models.MatchAny(any=sorted(roles)))
    assert client.filters == [models.Filter(must=[condition])]


def test_the_role_field_has_a_keyword_index(make_document: MakeDocument) -> None:
    _, client = build([indexed(make_document())])

    assert client.payload_indexes == [("allowed_roles", models.PayloadSchemaType.KEYWORD)]


def test_a_document_missing_from_the_store_is_dropped(make_document: MakeDocument) -> None:
    retriever, _ = build([], entries=[entry(indexed(make_document()))])

    assert retriever.retrieve("Body text", {Role.EMPLOYEE}) == []


def test_hits_under_the_floor_are_dropped(make_document: MakeDocument) -> None:
    documents = [
        indexed(make_document(id="DOC-MATCH", title="Parking", body="Parking permits")),
        indexed(make_document(id="DOC-OTHER", title="Holidays", body="Observed holidays")),
    ]
    retriever, _ = build(documents, floor=0.5)
    found = retriever.retrieve("parking permits", {Role.EMPLOYEE})

    assert [doc.document.id for doc in found] == ["DOC-MATCH"]


def test_at_most_top_k_documents_are_kept(make_document: MakeDocument) -> None:
    documents = [indexed(make_document(id=f"DOC-{n}", body="leave " * n)) for n in range(1, 8)]
    retriever, _ = build(documents, top_k=3)

    assert len(retriever.retrieve("leave", {Role.EMPLOYEE})) == 3


def test_several_chunks_of_one_document_give_one_result(make_document: MakeDocument) -> None:
    document = indexed(make_document())
    retriever, _ = build([document], entries=[entry(document, number) for number in range(3)])

    found = retriever.retrieve("Body text", {Role.EMPLOYEE})

    assert [doc.document.id for doc in found] == ["DOC-TEST"]
