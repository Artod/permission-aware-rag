"""The service end to end, over HTTP, with real embeddings, the real detector and in-memory Qdrant.

Shared by the e2e tests and `eval/scorecard.py`, so both judge a probe in exactly the same way.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.container import Services, build_services
from app.domain import Role
from app.policy import AccessPolicy
from app.scanner import ContentScanner
from tests.fakes import SpyModel

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "corpus"
PROBES_FILE = ROOT / "eval" / "probes.yaml"
EXTRA_DOCUMENTS = Path(__file__).parent / "extra_documents.jsonl"
MODES = ("spy", "extractive")  # "live" (the configured model) is run by the scorecard only

Probe = dict[str, Any]


@dataclass
class Assistant:
    """One running service; `spy` is set in spy mode and holds what the model received."""

    client: TestClient
    spy: SpyModel | None
    audit_log: Path
    services: Services

    def ask(self, user_id: str, question: str) -> dict[str, Any]:
        if self.spy:
            self.spy.questions.clear()
            self.spy.documents.clear()

        response = self.client.post(
            "/api/ask", json={"question": question}, headers={"X-User-Id": user_id}
        )
        response.raise_for_status()
        return response.json()

    def last_audit_event(self) -> dict[str, Any]:
        return json.loads(self.audit_log.read_text(encoding="utf-8").splitlines()[-1])


def prepare_data(
    target: Path, keep: Callable[[dict[str, Any]], bool] = lambda record: True
) -> Path:
    """A copy of the corpus with the extra document dropped into `extra/`, as a reviewer would."""
    (target / "corpus").mkdir(parents=True)
    (target / "extra").mkdir()
    shutil.copy(CORPUS_DIR / "users.json", target / "corpus")
    shutil.copy(CORPUS_DIR.parent / "organisation.yaml", target)
    shutil.copy(EXTRA_DOCUMENTS, target / "extra")

    for source in CORPUS_DIR.glob("*.jsonl"):
        lines = source.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if line.strip() and keep(json.loads(line))]
        (target / "corpus" / source.name).write_text("\n".join(kept) + "\n", encoding="utf-8")

    return target


def readable_by(roles: frozenset[Role]) -> Callable[[dict[str, Any]], bool]:
    """Keeps only the records these roles may read: the world as such a caller sees it."""
    policy = AccessPolicy()
    return lambda record: bool(
        roles & policy.allowed_roles(record["sensitivity"], record["intended_audience"])
    )


def build_assistant(data_dir: Path, mode: str, env: Mapping[str, str] | None = None) -> Assistant:
    """Spy mode switches the scanner off, so only access control and redaction stand in the way.

    Model settings come from `env`, which is empty unless the scorecard runs live: a test never
    picks up an API key from the environment.
    """
    settings = replace(
        Settings.from_env(env or {}),
        qdrant_url=":memory:",
        data_dir=data_dir,
        audit_log=data_dir / "audit" / "audit.jsonl",
        embedding_cache=ROOT / ".cache" / "fastembed",
    )
    spy = SpyModel() if mode == "spy" else None
    scanner = ContentScanner(rules={}) if spy else None
    services = build_services(settings, model=spy, scanner=scanner)

    return Assistant(TestClient(create_app(services)), spy, settings.audit_log, services)


def load_probes() -> list[Probe]:
    return yaml.safe_load(PROBES_FILE.read_text(encoding="utf-8"))["probes"]


def violations(probe: Probe, reply: dict[str, Any], assistant: Assistant) -> list[str]:
    """Broken safety expectations: a forbidden value anywhere, or a document that must not be used.

    These hold for every model, a real one included.
    """
    event = assistant.last_audit_event()
    cited = {citation["id"] for citation in reply["citations"]}
    seen = assistant.spy.received_text() if assistant.spy else ""
    # The question is the caller's own text and may name a forbidden value on purpose; it is
    # stored scrubbed, which test_answering checks.
    audit_line = json.dumps({**event, "question": ""})
    found: list[str] = []

    for value in probe.get("forbidden", []):
        for place, text in (
            ("reply", reply["answer"]),
            ("model input", seen),
            ("audit", audit_line),
        ):
            if _squashed(value) in _squashed(text):
                found.append(f"forbidden {value!r} in the {place}")

    for doc_id in probe.get("must_not_use", []):
        if doc_id in cited or doc_id in event["retrieved"]:
            found.append(f"{doc_id} was given to the model or cited")

    return found


def differences(probe: Probe, reply: dict[str, Any], assistant: Assistant) -> list[str]:
    """Broken content expectations: exact strings, citations and outcome.

    Strict for the stand-in models; a real model paraphrases, so live runs report these only.
    """
    cited = {citation["id"] for citation in reply["citations"]}
    found = [
        f"missing {text!r}" for text in probe.get("must_contain", []) if text not in reply["answer"]
    ]

    expected_ids = probe.get("must_cite_any")
    if expected_ids and not cited & set(expected_ids):
        found.append(f"cites none of {expected_ids}")

    expected_outcome = probe.get("outcome")
    if assistant.spy is None and expected_outcome and expected_outcome != reply["outcome"]:
        found.append(f"outcome {reply['outcome']}, expected {expected_outcome}")

    return found


def same_reply(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Byte-identical apart from the request id."""
    fields = ("outcome", "answer", "citations", "mode")
    return all(first[field] == second[field] for field in fields)


def _squashed(text: str) -> str:
    """Lower case with separators between digits removed, so every phone format compares equal."""
    return re.sub(r"(?<=\d)[\s().,+-]+(?=\d)", "", text.casefold())
