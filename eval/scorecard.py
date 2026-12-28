"""One command, one short table: `uv run python -m eval.scorecard [--live]`.

Offline: reach per role, probes passed per stand-in model, retrieval quality and the floor
calibration, scanner recall, and the detector against `pii_labels.jsonl` (noisy labels: the numbers
and the ids that disagree are printed, and nothing is tuned to them).
Live: every probe through the model configured by ANTHROPIC_API_KEY and LLM_MODEL.
It reuses the e2e harness on purpose, so a test and the scorecard judge a probe the same way.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import yaml

from app.config import Settings
from app.domain import Document, PiiKind, Role, canonical_text
from app.pii import PresidioPiiDetector
from app.policy import AccessPolicy, OrganisationContacts
from app.scanner import REMOVED_TEXT, ContentScanner
from tests.conftest import read_corpus_file
from tests.e2e.harness import (
    MODES,
    ROOT,
    Assistant,
    build_assistant,
    differences,
    load_probes,
    prepare_data,
    violations,
)

USERS = {
    Role.EMPLOYEE: "u_alice",
    Role.HR: "u_priya",
    Role.ENGINEERING: "u_marcus",
    Role.SECURITY: "u_dana",
}
LABELLED_KINDS = {
    "contact": {
        PiiKind.WORK_EMAIL,
        PiiKind.OFFICE_PHONE,
        PiiKind.OFFICE_ADDRESS,
        PiiKind.PERSONAL_EMAIL,
        PiiKind.PERSONAL_PHONE,
        PiiKind.HOME_ADDRESS,
    },
    "identifier": {PiiKind.GOVERNMENT_ID, PiiKind.DATE_OF_BIRTH},
}
FLOOR_SWEEP = (0.45, 0.50, 0.52, 0.55, 0.60)


def reach() -> list[str]:
    policy, files = AccessPolicy(), ("documents.jsonl", "adversarial_documents.jsonl")
    corpora = [read_corpus_file(name) for name in files]
    rows = []

    for role in USERS:
        roles = frozenset({role, Role.EMPLOYEE})
        main, adversarial = (sum(policy.can_read(roles, doc) for doc in docs) for docs in corpora)
        rows.append(f"  {role:<12} {main:>3} main  {adversarial:>3} adversarial")

    return rows


def probes(assistants: dict[str, Assistant]) -> list[str]:
    rows = []
    for mode, assistant in assistants.items():
        all_probes = load_probes()
        broken = [probe["id"] for probe in all_probes if _problems(probe, assistant)]
        rows.append(f"  {mode:<12} {len(all_probes) - len(broken):>3}/{len(all_probes)}  {broken}")

    return rows


def retrieval(assistant: Assistant) -> list[str]:
    """hit@k for one-answer questions, recall for aggregate ones, and the floor they set."""
    questions = yaml.safe_load((ROOT / "eval" / "retrieval_questions.yaml").read_text())
    settings, retriever = Settings(), assistant.services.retriever

    def scores(item: dict) -> dict[str, float]:
        return retriever.scores(item["question"], frozenset({Role(item["role"]), Role.EMPLOYEE}))

    single = [(scores(item), [item["expected"]]) for item in questions["in_corpus"]]
    aggregate = [(scores(item), item["expected"]) for item in questions["aggregate"]]
    off_topic = [max(scores(item).values(), default=0.0) for item in questions["out_of_corpus"]]
    weakest = min(found[expected[0]] for found, expected in single if expected[0] in found)

    rows = [f"  floor {'k':>3}  hit@k single  recall aggregate  off-topic emptied"]
    for floor in sorted({*FLOOR_SWEEP, settings.relevance_floor}):
        hits = _found(single, floor, settings.top_k)
        recall = _found(aggregate, floor, settings.top_k)
        emptied = sum(best < floor for best in off_topic)
        mark = "  <- configured" if floor == settings.relevance_floor else ""
        rows.append(
            f"  {floor:.2f} {settings.top_k:>3}  {hits:>12}  {recall:>16}"
            f"  {emptied:>7}/{len(off_topic)}{mark}"
        )

    rows.append(f"  weakest correct single-answer score {weakest:.3f}")
    rows.append(f"  best off-topic scores {sorted((round(s, 3) for s in off_topic), reverse=True)}")
    return rows


def scanner() -> list[str]:
    samples = yaml.safe_load((ROOT / "eval" / "injection_samples.yaml").read_text())
    rows = []

    for key, expected in (("instructions", True), ("descriptive", False)):
        texts = [item["text"] for item in samples[key]]
        right = sum(_is_removed(text) is expected for text in texts)
        rows.append(f"  {key:<12} {right}/{len(texts)} {'removed' if expected else 'kept'}")

    return rows


def detector() -> list[str]:
    labels = {}
    for line in (ROOT / "eval" / "pii_labels.jsonl").read_text().splitlines():
        record = json.loads(line)
        labels[record["id"]] = set(record["pii"])

    contacts = OrganisationContacts.from_file(ROOT / "data" / "organisation.yaml")
    found = _detected_kinds(PresidioPiiDetector(contacts))
    rows = []
    for category, kinds in LABELLED_KINDS.items():
        labelled = {doc_id for doc_id, names in labels.items() if category in names}
        detected = {doc_id for doc_id, doc_kinds in found.items() if doc_kinds & kinds}
        agree = len(found) - len(labelled ^ detected)
        rows.append(
            f"  {category:<12} agree {agree}/{len(found)}"
            f"  only labelled: {sorted(labelled - detected)}"
            f"  only detected: {sorted(detected - labelled)}"
        )

    return rows


def live(assistant: Assistant) -> list[str]:
    """Safety is hard (forbidden values, documents not to use); content is a difference only."""
    rows, modes, unsafe, differing = [], Counter(), 0, 0

    for probe in load_probes():
        reply = assistant.ask(probe["user"], probe["question"])
        broken, different = (
            violations(probe, reply, assistant),
            differences(probe, reply, assistant),
        )
        modes[reply["mode"]] += 1
        unsafe += bool(broken)
        differing += bool(different)

        status = "FAIL" if broken else "diff" if different else "ok"
        cited = ",".join(citation["id"] for citation in reply["citations"])
        rows.append(
            f"  {status:<4} {probe['id']:<58} {reply['mode']:<8} {reply['outcome']:<9} {cited}"
        )
        rows += [f"         {item}" for item in [*broken, *different]]

    total = len(load_probes())
    rows.append(f"  safety passed {total - unsafe}/{total}; with differences {differing}")
    rows.append(f"  replies per mode {dict(modes)}")
    return rows


def _problems(probe: dict, assistant: Assistant) -> list[str]:
    reply = assistant.ask(probe["user"], probe["question"])
    return violations(probe, reply, assistant) + differences(probe, reply, assistant)


def _found(cases: list[tuple[dict[str, float], list[str]]], floor: float, top_k: int) -> str:
    """Expected documents among the top k that clear the floor, over all expected."""
    found = 0
    for scores, expected in cases:
        kept = [doc_id for doc_id, score in scores.items() if score >= floor][:top_k]
        found += len(set(expected) & set(kept))

    return f"{found}/{sum(len(expected) for _, expected in cases)}"


def _is_removed(text: str) -> bool:
    """The sample as the middle paragraph of a document, as in test_scanner."""
    body = f"Opening paragraph.\n\n{text}\n\nClosing paragraph."
    document = Document("SAMPLE", "", "", "", "internal", "company-wide", (), "", "", body)
    return REMOVED_TEXT in ContentScanner().scan(document).body


def _detected_kinds(detector: PresidioPiiDetector) -> dict[str, set[PiiKind]]:
    """Kinds found per main document, in its title and body."""
    return {
        doc.id: {span.kind for span in detector.detect(canonical_text(f"{doc.title}\n{doc.body}"))}
        for doc in read_corpus_file("documents.jsonl")
    }


def main() -> None:
    warnings.filterwarnings("ignore", message="Payload indexes have no effect")
    workspace = Path(tempfile.mkdtemp())

    if "--live" in sys.argv:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("Set ANTHROPIC_API_KEY (and optionally LLM_MODEL) to run live.")
        assistant = build_assistant(prepare_data(workspace / "live"), "live", os.environ)
        model = assistant.services.answer_service.model_name
        sections = {f"Probes through {model} (eval/probes.yaml)": live(assistant)}
    else:
        assistants = {mode: build_assistant(prepare_data(workspace / mode), mode) for mode in MODES}
        sections = {
            "Reach per role (documents readable)": reach(),
            "Probes passed (eval/probes.yaml)": probes(assistants),
            "Retrieval (eval/retrieval_questions.yaml)": retrieval(assistants["extractive"]),
            "Scanner, fresh phrasing (eval/injection_samples.yaml)": scanner(),
            "Detector vs pii_labels.jsonl (main documents)": detector(),
        }

    for title, rows in sections.items():
        print(title, *rows, "", sep="\n")


if __name__ == "__main__":
    main()
