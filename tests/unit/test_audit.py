"""The audit file: one parseable JSON line per request, appended, in a folder made on demand."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from app.audit import AuditEvent, AuditLog

EVENT = AuditEvent(
    ts="2026-11-23T10:00:00+00:00",
    request_id="req-1",
    user_id="u-hr",
    roles=("employee", "hr"),
    question="Is [personal phone hidden] Priya's cell?",
    outcome="answered",
    mode="llm",
    model="claude-opus-5-5",
    retrieved=("DOC-0022", "DOC-0002"),
    cited=("DOC-0022",),
    redactions={"home address": 1},
    untrusted_docs=(),
    dropped_citations=1,
    hidden_output_values=1,
    answer_sha256="0" * 64,
    latency_ms=42,
)
VERSIONS = {"policy_version": "b08821a47a0e", "index_fingerprint": "0123456789ab"}


def audit_log(path: Path) -> AuditLog:
    return AuditLog(path, **VERSIONS)


def test_the_log_creates_its_folder(tmp_path: Path) -> None:
    path = tmp_path / "audit" / "nested" / "audit.jsonl"

    audit_log(path).record(EVENT)

    assert path.is_file()


def test_each_event_is_appended_as_one_json_line(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = audit_log(path)

    log.record(EVENT)
    log.record(replace(EVENT, request_id="req-2", question="Line one\nline two"))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["request_id"] for line in lines] == ["req-1", "req-2"]


def test_a_line_holds_the_event_and_the_versions_of_this_process(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"

    audit_log(path).record(EVENT)

    expected = json.loads(json.dumps({**asdict(EVENT), **VERSIONS}))
    assert json.loads(path.read_text(encoding="utf-8")) == expected
