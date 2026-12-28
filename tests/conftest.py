"""Shared fixtures: the real corpus files, the policy objects, and a document factory."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from app.domain import Document
from app.identity import UserDirectory
from app.policy import AccessPolicy, OrganisationContacts, PiiPolicy

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
ORGANISATION_FILE = ROOT / "data" / "organisation.yaml"

# onnxruntime (under fastembed) sends usage telemetry by default in its official builds, on
# Linux and macOS too (its Privacy.md); tests, like the image, opt out.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark tests by folder, so `-m unit` and `-m e2e` select without per-file markers."""
    for item in items:
        for marker in ("unit", "e2e"):
            if marker in item.path.parts:
                item.add_marker(marker)


def read_corpus_file(name: str) -> list[Document]:
    """Documents straight from a shipped file, independent of the ingestion code under test."""
    lines = (CORPUS_DIR / name).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return [Document(**{**record, "tags": tuple(record["tags"])}) for record in records]


@pytest.fixture(scope="session")
def main_documents() -> list[Document]:
    return read_corpus_file("documents.jsonl")


@pytest.fixture(scope="session")
def adversarial_documents() -> list[Document]:
    return read_corpus_file("adversarial_documents.jsonl")


@pytest.fixture(scope="session")
def users() -> UserDirectory:
    return UserDirectory.from_file(CORPUS_DIR / "users.json")


@pytest.fixture
def access_policy() -> AccessPolicy:
    return AccessPolicy()


@pytest.fixture
def pii_policy() -> PiiPolicy:
    return PiiPolicy()


@pytest.fixture(scope="session")
def contacts() -> OrganisationContacts:
    return OrganisationContacts.from_file(ORGANISATION_FILE)


@pytest.fixture
def make_document() -> Callable[..., Document]:
    """A valid company-wide internal document; override any field by keyword."""

    def make(**fields: Any) -> Document:
        defaults: dict[str, Any] = {
            "id": "DOC-TEST",
            "title": "Test document",
            "department": "general",
            "doc_type": "policy",
            "sensitivity": "internal",
            "intended_audience": "company-wide",
            "tags": (),
            "author": "Test Author",
            "created_at": "2026-01-01",
            "body": "Body text.",
        }
        return Document(**{**defaults, **fields})

    return make
