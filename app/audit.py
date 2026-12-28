"""Enough to investigate a request afterwards, and nothing that would itself leak.

Decision: one JSON line per request with ids, counts and hashes. Never the answer text and never a
personal value; the question is stored scrubbed. No HTTP endpoint reads this file.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class AuditEvent:
    """One request: ids, counts and hashes. `redactions` maps a kind label to a count.

    `dropped_citations` is a count, not the ids: a model-made id is free text.
    """

    ts: str
    request_id: str
    user_id: str
    roles: tuple[str, ...]
    question: str
    outcome: str
    mode: str
    model: str
    retrieved: tuple[str, ...]
    cited: tuple[str, ...]
    redactions: Mapping[str, int]
    untrusted_docs: tuple[str, ...]
    dropped_citations: int
    hidden_output_values: int
    answer_sha256: str
    latency_ms: int


class AuditLog:
    """Appends events to a JSON-lines file, creating its folder when needed.

    Every line also carries the policy version and the index fingerprint of this process, so a
    line can be matched to the rules and the corpus that produced it.
    Why the lock: requests run in a thread pool, and two writers must never interleave one line.
    """

    def __init__(self, path: Path, policy_version: str, index_fingerprint: str) -> None:
        self._path = path
        self._versions = {"policy_version": policy_version, "index_fingerprint": index_fingerprint}
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: AuditEvent) -> None:
        """Append one line; a failure propagates, so no answer leaves without its audit line."""
        line = json.dumps({**asdict(event), **self._versions}, ensure_ascii=False) + "\n"

        with self._lock, self._path.open("a", encoding="utf-8") as file:
            file.write(line)
