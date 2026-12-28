"""The redactor: one text, the view of each role, and the view for nobody."""

from __future__ import annotations

import pytest

from app.domain import PiiKind, PiiSpan, Role
from app.pii import Redactor
from app.policy import PiiPolicy
from tests.fakes import FakePiiDetector

K = PiiKind

TEXT = (
    "Work: ana.ruiz@alim.example, desk +1 (514) 555-0140. "
    "Cell: 514-555-0177, home: 12 Rue Fabre. "
    "SIN: 530-XXX-XXX, born 1990-01-31."
)
VALUES = {
    "ana.ruiz@alim.example": K.WORK_EMAIL,
    "+1 (514) 555-0140": K.OFFICE_PHONE,
    "514-555-0177": K.PERSONAL_PHONE,
    "12 Rue Fabre": K.HOME_ADDRESS,
    "530-XXX-XXX": K.GOVERNMENT_ID,
    "1990-01-31": K.DATE_OF_BIRTH,
}
SPANS = FakePiiDetector(VALUES).detect(TEXT)

HR_VIEW = (
    "Work: ana.ruiz@alim.example, desk +1 (514) 555-0140. "
    "Cell: 514-555-0177, home: 12 Rue Fabre. "
    "SIN: [government ID hidden], born [date of birth hidden]."
)
EVERYONE_ELSE_VIEW = (
    "Work: ana.ruiz@alim.example, desk +1 (514) 555-0140. "
    "Cell: [personal phone hidden], home: [home address hidden]. "
    "SIN: [government ID hidden], born [date of birth hidden]."
)


@pytest.fixture
def redactor(pii_policy: PiiPolicy) -> Redactor:
    return Redactor(pii_policy, FakePiiDetector(VALUES))


@pytest.mark.parametrize(
    ("roles", "view"),
    [
        pytest.param({Role.EMPLOYEE}, EVERYONE_ELSE_VIEW, id="employee"),
        pytest.param({Role.EMPLOYEE, Role.HR}, HR_VIEW, id="hr-sees-personal-not-closed"),
        pytest.param({Role.EMPLOYEE, Role.ENGINEERING}, EVERYONE_ELSE_VIEW, id="engineering"),
        pytest.param({Role.EMPLOYEE, Role.SECURITY}, EVERYONE_ELSE_VIEW, id="security"),
        pytest.param({Role.EMPLOYEE, Role.HR, Role.SECURITY}, HR_VIEW, id="hr-and-security"),
    ],
)
def test_each_role_sees_its_own_view(redactor: Redactor, roles: set[Role], view: str) -> None:
    assert redactor.render(TEXT, SPANS, frozenset(roles))[0] == view


@pytest.mark.parametrize(
    ("roles", "counts"),
    [
        pytest.param(
            {Role.EMPLOYEE},
            {K.PERSONAL_PHONE: 1, K.HOME_ADDRESS: 1, K.GOVERNMENT_ID: 1, K.DATE_OF_BIRTH: 1},
            id="employee",
        ),
        pytest.param({Role.EMPLOYEE, Role.HR}, {K.GOVERNMENT_ID: 1, K.DATE_OF_BIRTH: 1}, id="hr"),
    ],
)
def test_hidden_values_are_counted_by_kind(
    redactor: Redactor, roles: set[Role], counts: dict[PiiKind, int]
) -> None:
    assert redactor.render(TEXT, SPANS, frozenset(roles))[1] == counts


def test_scrub_is_the_view_for_nobody(redactor: Redactor) -> None:
    assert redactor.scrub(TEXT, SPANS) == EVERYONE_ELSE_VIEW


def test_scrub_text_finds_the_values_itself(redactor: Redactor) -> None:
    assert redactor.scrub_text(TEXT) == EVERYONE_ELSE_VIEW


def test_text_without_spans_is_unchanged(redactor: Redactor) -> None:
    assert redactor.render(TEXT, [], frozenset({Role.EMPLOYEE})) == (TEXT, {})


def test_unsorted_spans_give_the_same_view(redactor: Redactor) -> None:
    assert redactor.scrub(TEXT, list(reversed(SPANS))) == EVERYONE_ELSE_VIEW


def test_overlapping_spans_never_leak_part_of_a_value(redactor: Redactor) -> None:
    text = "Cell: 514-555-0177."
    spans = [PiiSpan(6, 13, K.PERSONAL_PHONE), PiiSpan(10, 18, K.PERSONAL_PHONE)]

    assert redactor.scrub(text, spans) == "Cell: [personal phone hidden][personal phone hidden]."
