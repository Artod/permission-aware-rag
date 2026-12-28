"""The only place where objects are built and wired together.

Decision: every class gets its dependencies through the constructor, so tests build the same graph
with a spy model or a scanner without rules, and nothing reads global state.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import anthropic
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.answering import AnswerService, OutputGuard
from app.audit import AuditLog
from app.config import Settings
from app.identity import UserDirectory
from app.ingest import CorpusLoader, Ingestor, IngestReport, index_fingerprint
from app.llm import AnswerModel, AnthropicAnswerModel, ExtractiveAnswerModel, PromptBuilder
from app.pii import PresidioPiiDetector, Redactor
from app.policy import AccessPolicy, OrganisationContacts, PiiPolicy
from app.retrieval import DocumentStore, FastEmbedEmbedder, Retriever, VectorIndex
from app.scanner import ContentScanner

logger = logging.getLogger(__name__)

COLLECTION = "documents"
CONNECT_ATTEMPTS = 30
MODEL_TIMEOUT_SECONDS = 30.0  # the SDK default is minutes; the extractive fallback should not wait


@dataclass(frozen=True)
class Services:
    """Everything the API needs, built once at startup."""

    users: UserDirectory
    answer_service: AnswerService
    retriever: Retriever  # for the evaluation's floor calibration; the API does not use it
    report: IngestReport
    policy_version: str
    index_fingerprint: str


def build_services(
    settings: Settings,
    model: AnswerModel | None = None,
    scanner: ContentScanner | None = None,
) -> Services:
    """Ingest the corpus and build the request path.

    Tests pass a spy `model` or a `scanner` without rules; otherwise the model comes from the
    settings (none without an API key, which means extractive mode).
    """
    model = model or _language_model(settings)
    access, pii_policy = AccessPolicy(), PiiPolicy()
    contacts = OrganisationContacts.from_file(settings.organisation_file)
    detector = PresidioPiiDetector(contacts)
    redactor = Redactor(pii_policy, detector)

    embedder = FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache)
    index = VectorIndex(_connect(settings.qdrant_url), COLLECTION, embedder)
    store = DocumentStore()

    scanner = scanner or ContentScanner()
    documents, skipped = CorpusLoader().load(settings.corpus_dirs)
    report = Ingestor(scanner, detector, redactor, access, store, index).run(documents, skipped)
    fingerprint = index_fingerprint(
        settings.corpus_dirs,
        access.version,
        settings.embedding_model,
        scanner.version,
        contacts.version,
    )

    retriever = Retriever(index, store, access, settings.top_k, settings.relevance_floor)
    answer_service = AnswerService(
        retriever=retriever,
        redactor=redactor,
        model=model,
        fallback=ExtractiveAnswerModel(),
        guard=OutputGuard(detector, pii_policy),
        audit=AuditLog(settings.audit_log, access.version, fingerprint),
    )
    return Services(
        users=UserDirectory.from_file(settings.users_file),
        answer_service=answer_service,
        retriever=retriever,
        report=report,
        policy_version=access.version,
        index_fingerprint=fingerprint,
    )


def _language_model(settings: Settings) -> AnswerModel | None:
    """The model of the configured provider (`LLM_PROVIDER`); None means extractive mode.

    The only place a provider is chosen; the rest of the code sees `AnswerModel`. Another
    provider is a new `AnswerModel` class, a builder like `_anthropic_model` and a `case` here.
    An unknown name is not an error: the service runs without a model (the stricter mode), a
    warning names it in the log, and `/health` shows the mode.
    """
    match settings.llm_provider:
        case "anthropic":
            return _anthropic_model(settings)
        case _:
            logger.warning("Unknown LLM_PROVIDER %r; running with no model", settings.llm_provider)
            return None


def _anthropic_model(settings: Settings) -> AnswerModel | None:
    """Claude through the official SDK, with its own settings; None without an API key."""
    if not settings.anthropic_api_key:
        return None

    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key, timeout=MODEL_TIMEOUT_SECONDS, max_retries=1
    )
    return AnthropicAnswerModel(client, settings.llm_model, PromptBuilder())


def _connect(url: str) -> QdrantClient:
    """Qdrant may still be starting: retry about once a second, then let the error surface."""
    client = QdrantClient(location=url)

    for _ in range(CONNECT_ATTEMPTS - 1):
        try:
            client.get_collections()
            return client
        except ResponseHandlingException:
            logger.info("Waiting for the vector database")
            time.sleep(1)

    client.get_collections()
    return client
