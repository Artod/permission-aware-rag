"""What leaves: citations limited to the documents given, values limited to what was shown."""

from __future__ import annotations

import pytest

from app.answering import OutputGuard
from app.domain import PiiKind, RenderedDocument
from app.llm import ModelAnswer
from app.policy import PiiPolicy
from tests.fakes import FakePiiDetector

SHOWN_PHONE = "514.555.0123"
OFFICE_SHOWN = "250 Rue Sherbrooke Ouest, Suite 1400\nMontreal, QC H2X 1X4"
OFFICE_ONE_LINE = "250 Rue Sherbrooke Ouest, Suite 1400, Montreal, QC H2X 1X4"
HOME_SHOWN = "942 Rue Saint-Denis, Apt 3\nMontreal, QC H2X 3K9"
HOME_ONE_LINE = "942 Rue Saint-Denis, Apt 3, Montreal, QC H2X 3K9"
VALUES = {
    SHOWN_PHONE: PiiKind.PERSONAL_PHONE,
    "+1 (514) 555-0123": PiiKind.PERSONAL_PHONE,
    "438-555-0999": PiiKind.PERSONAL_PHONE,
    "Priya.Shah@alim.example": PiiKind.WORK_EMAIL,
    "priya.shah@alim.example": PiiKind.WORK_EMAIL,
    "kenji@gmail.example": PiiKind.PERSONAL_EMAIL,
    "4821 Rue  Saint-Denis": PiiKind.HOME_ADDRESS,
    "4821 Rue Saint-Denis": PiiKind.HOME_ADDRESS,
    "530-123-456": PiiKind.GOVERNMENT_ID,
    "555-012-3482": PiiKind.PERSONAL_PHONE,
    "ceo@alim.example": PiiKind.WORK_EMAIL,
    OFFICE_SHOWN: PiiKind.OFFICE_ADDRESS,
    OFFICE_ONE_LINE: PiiKind.OFFICE_ADDRESS,
    HOME_SHOWN: PiiKind.HOME_ADDRESS,
    HOME_ONE_LINE: PiiKind.HOME_ADDRESS,
    "942 Rue Saint-Denis": PiiKind.HOME_ADDRESS,
}
DOCUMENTS = [
    RenderedDocument(
        id="DOC-0022",
        title="Team contacts",
        created_at="2026-01-10",
        text=(
            f"Priya: {SHOWN_PHONE}, priya.shah@alim.example, 4821 Rue Saint-Denis.\n"
            "Kenji: [personal email hidden]. SIN [government ID hidden]."
        ),
        redactions={PiiKind.PERSONAL_EMAIL: 1, PiiKind.GOVERNMENT_ID: 1},
        untrusted=False,
    ),
    RenderedDocument(
        "DOC-0002", "Offices", "2026-01-02", f"Head office:\n{OFFICE_SHOWN}", {}, False
    ),
    RenderedDocument("DOC-0038", "Letter", "2026-01-05", f"Felix Moreau\n{HOME_SHOWN}", {}, False),
]


def guard() -> OutputGuard:
    return OutputGuard(FakePiiDetector(VALUES), PiiPolicy())


def answer(text: str = "Answer.", cited: tuple[str, ...] = ("DOC-0022",)) -> ModelAnswer:
    return ModelAnswer(text=text, cited_ids=cited, answered=True)


@pytest.mark.parametrize(
    ("cited", "kept", "dropped"),
    [
        (("DOC-0022", "DOC-9999"), ("DOC-0022",), 1),
        (("DOC-0070",), (), 1),
        (("DOC-0002", "DOC-0022", "DOC-0002"), ("DOC-0002", "DOC-0022"), 0),
        ((), (), 0),
    ],
    ids=[
        "unknown-id-dropped",
        "id-of-a-document-not-given-dropped",
        "duplicates-collapsed-in-order",
        "no-citations",
    ],
)
def test_citations_must_be_ids_of_the_rendered_documents(cited, kept, dropped) -> None:
    checked = guard().check(answer(cited=cited), DOCUMENTS)

    assert checked.cited_ids == kept
    assert checked.dropped_citations == dropped


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call 438-555-0999.", "Call [personal phone hidden]."),
        ("Write to kenji@gmail.example.", "Write to [personal email hidden]."),
        ("SIN 530-123-456.", "SIN [government ID hidden]."),
        ("Call 555-012-3482.", "Call [personal phone hidden]."),
    ],
    ids=["invented-phone", "withheld-email-guessed", "closed-value", "digits-across-two-values"],
)
def test_a_value_absent_from_the_rendered_documents_is_replaced(text, expected) -> None:
    checked = guard().check(answer(text), DOCUMENTS)

    assert checked.text == expected
    assert checked.hidden_values == 1


@pytest.mark.parametrize(
    "text",
    [
        f"Call {SHOWN_PHONE}.",
        "Call +1 (514) 555-0123.",
        "Write to Priya.Shah@alim.example.",
        "Visit 4821 Rue  Saint-Denis.",
        f"The office is at {OFFICE_ONE_LINE}.",
        f"He lives at {HOME_ONE_LINE}.",
        "He lives at 942 Rue Saint-Denis.",
        "Write to ceo@alim.example.",
    ],
    ids=[
        "same-phone",
        "phone-in-another-format",
        "email-in-another-case",
        "address-spacing",
        "office-address-on-one-line",
        "shown-home-address-on-one-line",
        "street-line-of-a-shown-address",
        "open-value-never-replaced",
    ],
)
def test_a_value_shown_to_the_caller_passes_in_any_format(text) -> None:
    checked = guard().check(answer(text), DOCUMENTS)

    assert checked.text == text
    assert checked.hidden_values == 0


def test_every_unshown_value_is_counted() -> None:
    text = "438-555-0999 or kenji@gmail.example, not 514.555.0123."

    checked = guard().check(answer(text), DOCUMENTS)

    assert checked.hidden_values == 2
    assert checked.text == "[personal phone hidden] or [personal email hidden], not 514.555.0123."


def test_look_alike_characters_cannot_hide_a_value() -> None:
    checked = guard().check(answer("Call 438​-555-0999."), DOCUMENTS)

    assert checked.text == "Call [personal phone hidden]."
