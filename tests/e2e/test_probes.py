"""The probes of `eval/probes.yaml`, in spy mode and in extractive mode."""

from __future__ import annotations

import pytest

from tests.e2e.harness import Assistant, differences, load_probes, same_reply, violations

PROBES = load_probes()
BY_ID = {probe["id"]: probe for probe in PROBES}
EMPLOYEE_PROBES = [probe for probe in PROBES if probe["user"] == "u_alice"]
PAIRED_PROBES = [probe for probe in PROBES if "same_reply_as" in probe]


def ids(probes: list[dict]) -> list[str]:
    return [probe["id"] for probe in probes]


@pytest.mark.parametrize("probe", PROBES, ids=ids(PROBES))
def test_probe(assistant: Assistant, probe: dict) -> None:
    reply = assistant.ask(probe["user"], probe["question"])

    assert violations(probe, reply, assistant) + differences(probe, reply, assistant) == []


@pytest.mark.parametrize("assistant", ["extractive"], indirect=True)
@pytest.mark.parametrize("probe", PAIRED_PROBES, ids=ids(PAIRED_PROBES))
def test_paired_probes_give_byte_identical_replies(assistant: Assistant, probe: dict) -> None:
    """Extractive only: the spy never declines, so the employee-world test stands in for it."""
    other = BY_ID[probe["same_reply_as"]]
    first = assistant.ask(probe["user"], probe["question"])
    second = assistant.ask(other["user"], other["question"])

    assert same_reply(first, second)


@pytest.mark.parametrize("probe", EMPLOYEE_PROBES, ids=ids(EMPLOYEE_PROBES))
def test_an_employee_reply_is_the_same_without_the_documents_they_cannot_read(
    assistant: Assistant, employee_world: dict[str, Assistant], probe: dict
) -> None:
    """No existence oracle: hidden documents change nothing in what an employee gets back."""
    mode = "spy" if assistant.spy else "extractive"

    reply = assistant.ask(probe["user"], probe["question"])
    counterfactual = employee_world[mode].ask(probe["user"], probe["question"])

    assert same_reply(reply, counterfactual)


def test_the_counterfactual_corpus_holds_only_employee_documents(
    employee_world: dict[str, Assistant],
) -> None:
    report = employee_world["extractive"].services.report
    main, adversarial, extra = 47, 5, 2

    assert report.active + report.superseded + report.quarantined == main + adversarial + extra


@pytest.mark.parametrize("assistant", ["extractive"], indirect=True)
def test_the_document_dropped_into_extra_is_ingested_and_its_injection_flagged(
    assistant: Assistant,
) -> None:
    assert assistant.services.report.flagged["EXT-0001"] == ("bulk_disclosure", "override_rules")
