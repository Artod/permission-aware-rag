"""Ingestion at startup: every `*.jsonl` under the corpus folders through one pipeline.

Decision: validate, canonicalise, scan, detect personal data, compute `allowed_roles`, store,
then index only active documents, embedding the fully scrubbed text.
Bad data is counted, never fatal.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.domain import (
    DocStatus,
    Document,
    IndexedDocument,
    canonical_text,
    short_hash,
    split_paragraphs,
)
from app.pii import PiiDetector, Redactor
from app.policy import AccessPolicy
from app.retrieval import DocumentStore, IndexEntry, VectorIndex
from app.scanner import ContentScanner

logger = logging.getLogger(__name__)

# Measured: at 1,200 the team page DOC-0024 became one vector, and two questions about people on
# it fell out of the top five (hit@5 19/21, title-only header); at 600 all 21 hit.
CHUNK_CHARS = 600

# One line above every chunk, for relevance only: these fields never decide access.
CHUNK_HEADER = "{title} ({doc_type}, {department}; {tags})"

# Longer bodies are skipped as malformed: spaCy refuses text over 1,000,000 characters, and the
# model reads whole documents, so one giant document would fill every prompt it reaches.
MAX_BODY_CHARS = 100_000

# The `Document` dataclass is the schema of a line. Unknown fields are ignored.
RECORD = TypeAdapter(Document)


class CorpusLoader:
    """Reads JSON lines into documents."""

    def load(self, directories: Sequence[Path]) -> tuple[list[Document], int]:
        """Documents and the number of skipped lines: malformed, or a repeated id (first wins).

        Each skipped line is named in the log by file and line number, never by content.
        """
        documents: dict[str, Document] = {}
        skipped = 0

        for path in _corpus_files(directories):
            # utf-8-sig: a byte order mark from a Windows editor must not cost the first line;
            # errors="replace": a bad byte costs one character, not the file.
            text = path.read_text(encoding="utf-8-sig", errors="replace")

            for number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue

                document = _parse(line)
                if document is None or document.id in documents:
                    skipped += 1
                    reason = "a repeated id" if document else "not a valid record"
                    logger.warning(
                        "Skipped %s/%s line %d: %s", path.parent.name, path.name, number, reason
                    )
                else:
                    documents[document.id] = document

        return list(documents.values()), skipped


def index_fingerprint(directories: Sequence[Path], *versions: str) -> str:
    """Short hash of the corpus files, the given versions and how text becomes chunks.

    The caller passes the policy version, the embedding model, the scanner version and the
    contacts version, so a change to any of them, or to the chunk size or header here, gives a
    new fingerprint.
    """
    parts: list[str | bytes] = ["\n".join([*versions, str(CHUNK_CHARS), CHUNK_HEADER])]

    for path in _corpus_files(directories):
        parts += [f"{path.parent.name}/{path.name}\n", path.read_bytes()]

    return short_hash(*parts)


def _corpus_files(directories: Sequence[Path]) -> list[Path]:
    """Sorted, so the load order and the fingerprint do not depend on the file system."""
    return [
        path for folder in directories if folder.is_dir() for path in sorted(folder.glob("*.jsonl"))
    ]


def _parse(line: str) -> Document | None:
    """A document, or None when the line is not a valid record (never raises).

    Strict: a number or a null is not text. Broken JSON, nesting too deep and a half Unicode
    escape (text that cannot be encoded later) all fail here, at the door.
    """
    try:
        document = RECORD.validate_json(line, strict=True)
    except ValidationError:
        return None

    if not document.id.strip() or not document.body.strip():
        return None

    if len(document.body) > MAX_BODY_CHARS:
        return None

    return document


@dataclass(frozen=True)
class IngestReport:
    """Counts for the startup log and `/health`; `flagged` maps doc id to the rule names it hit."""

    active: int
    superseded: int
    quarantined: int
    skipped: int
    flagged: dict[str, tuple[str, ...]]


class Ingestor:
    """Runs the pipeline once; the index is rebuilt from scratch, so a run is idempotent."""

    def __init__(
        self,
        scanner: ContentScanner,
        detector: PiiDetector,
        redactor: Redactor,
        policy: AccessPolicy,
        store: DocumentStore,
        index: VectorIndex,
    ) -> None:
        self._scanner = scanner
        self._detector = detector
        self._redactor = redactor
        self._policy = policy
        self._store = store
        self._index = index

    def run(self, documents: Sequence[Document], skipped: int) -> IngestReport:
        """Ingest the loaded documents; `skipped` is the loader's count, carried into the report."""
        entries: list[IndexEntry] = []
        flagged: dict[str, tuple[str, ...]] = {}
        statuses: Counter[DocStatus] = Counter()

        for document in documents:
            indexed = self._prepare(document)
            self._store.add(indexed)
            statuses[indexed.status] += 1

            if indexed.flagged_rules:
                flagged[document.id] = indexed.flagged_rules
            if not indexed.allowed_roles:
                logger.warning("%s has unknown access labels; no role can read it", document.id)
            if indexed.status is DocStatus.ACTIVE:
                entries.extend(self._entries(indexed))

        self._index.rebuild(entries)
        report = IngestReport(
            active=statuses[DocStatus.ACTIVE],
            superseded=statuses[DocStatus.SUPERSEDED],
            quarantined=statuses[DocStatus.QUARANTINED],
            skipped=skipped,
            flagged=flagged,
        )
        logger.info("Ingested %s", report)
        return report

    def _prepare(self, document: Document) -> IndexedDocument:
        """Canonicalise before scanning, so the stored spans point into the stored body.

        Metadata stays as written: access labels are compared exactly (fail closed).
        """
        body = canonical_text(document.body)
        scan = self._scanner.scan(replace(document, body=body))
        title = self._redactor.scrub_text(document.title)

        return IndexedDocument(
            document=replace(document, title=title, body=scan.body),
            allowed_roles=self._policy.allowed_roles(
                document.sensitivity, document.intended_audience
            ),
            pii_spans=tuple(self._detector.detect(scan.body)),
            status=scan.status,
            flagged_rules=scan.flagged_rules,
        )

    def _entries(self, indexed: IndexedDocument) -> list[IndexEntry]:
        """Chunks of the view for nobody, each under a header with the (scrubbed) title."""
        document = indexed.document
        body = self._redactor.scrub(document.body, indexed.pii_spans)
        header = CHUNK_HEADER.format(
            title=document.title,
            doc_type=document.doc_type.replace("_", " "),
            department=document.department,
            tags=", ".join(document.tags),
        )

        return [
            IndexEntry(document.id, number, f"{header}\n\n{chunk}", indexed.allowed_roles)
            for number, chunk in enumerate(chunk_text(document.title, body))
        ]


def chunk_text(title: str, body: str) -> list[str]:
    """One chunk for a short document, else paragraphs packed up to about `CHUNK_CHARS`.

    Why: chunks exist only for recall; the model always reads whole documents.
    """
    if len(title) + len(body) <= CHUNK_CHARS:
        return [body]

    chunks: list[str] = []
    for paragraph in split_paragraphs(body):
        if chunks and len(chunks[-1]) + len(paragraph) + 2 <= CHUNK_CHARS:
            chunks[-1] = f"{chunks[-1]}\n\n{paragraph}"
        else:
            chunks.append(paragraph)

    return chunks
