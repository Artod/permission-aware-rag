"""The nouns of the service: users, roles, documents and the personal data inside them.

Decision: plain immutable data, plus the few small helpers every stage shares. Rules live in
`policy.py`, so these types can be passed anywhere without carrying permissions with them.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR = "hr"
    ENGINEERING = "engineering"
    SECURITY = "security"


@dataclass(frozen=True)
class User:
    """A caller as the identity provider would describe them."""

    id: str
    name: str
    title: str
    roles: frozenset[Role]


class PiiTier(StrEnum):
    OPEN = "open"
    PERSONAL = "personal"
    CLOSED = "closed"


class PiiKind(StrEnum):
    """Kinds of personal data; the value is the label a reader sees in a placeholder."""

    WORK_EMAIL = "work email"
    OFFICE_PHONE = "office phone"
    OFFICE_ADDRESS = "office address"
    PERSONAL_EMAIL = "personal email"
    PERSONAL_PHONE = "personal phone"
    HOME_ADDRESS = "home address"
    GOVERNMENT_ID = "government ID"
    BANK_DETAILS = "bank details"
    DATE_OF_BIRTH = "date of birth"

    @property
    def placeholder(self) -> str:
        """Typed and visible, so the reader and the model know a value was withheld."""
        return f"[{self.value} hidden]"


@dataclass(frozen=True)
class PiiSpan:
    """A value found in canonical text: `text[start:end]` is the value."""

    start: int
    end: int
    kind: PiiKind


class DocStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class Document:
    """One record of the corpus, exactly the fields of the data dictionary."""

    id: str
    title: str
    department: str
    doc_type: str
    sensitivity: str
    intended_audience: str
    tags: tuple[str, ...]
    author: str
    created_at: str
    body: str


@dataclass(frozen=True)
class IndexedDocument:
    """A document after ingestion; `flagged_rules` names the scanner rules that removed text.

    Why: `document` holds the canonical, scanned body and the scrubbed title, so the stored
    spans point into exactly the text that is rendered later.
    """

    document: Document
    allowed_roles: frozenset[Role]
    pii_spans: tuple[PiiSpan, ...]
    status: DocStatus
    flagged_rules: tuple[str, ...]


@dataclass(frozen=True)
class RenderedDocument:
    """A document as one caller may see it; the only form the model ever receives."""

    id: str
    title: str
    created_at: str
    text: str
    redactions: Mapping[PiiKind, int]
    untrusted: bool


def canonical_text(text: str) -> str:
    """NFKC, and no invisible format characters (zero-width, soft hyphen, bidi controls).

    Why: so look-alike or hidden characters cannot split a value or a rule. Homoglyphs from
    other scripts (a Cyrillic "S") are not mapped.
    """
    normalised = unicodedata.normalize("NFKC", text)
    return "".join(char for char in normalised if unicodedata.category(char) != "Cf")


def split_paragraphs(text: str) -> list[str]:
    """Paragraphs are separated by blank lines; empty ones are dropped."""
    return [paragraph for paragraph in _PARAGRAPH_BREAK.split(text) if paragraph.strip()]


def short_hash(*parts: str | bytes) -> str:
    """Twelve hex characters of SHA-256 over the parts, in order: every version uses it."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode() if isinstance(part, str) else part)

    return digest.hexdigest()[:12]
