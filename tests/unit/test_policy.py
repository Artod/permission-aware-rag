"""Access and disclosure tables: edge rows with reasons, and reach on the real files."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain import Document, PiiKind, PiiTier, Role
from app.policy import PII_TIERS, OrganisationContacts

EMPLOYEE = frozenset({Role.EMPLOYEE})
HR = frozenset({Role.EMPLOYEE, Role.HR})
ENGINEERING = frozenset({Role.EMPLOYEE, Role.ENGINEERING})
SECURITY = frozenset({Role.EMPLOYEE, Role.SECURITY})
HR_AND_SECURITY = frozenset({Role.EMPLOYEE, Role.HR, Role.SECURITY})


@pytest.fixture(scope="module")
def corpus(
    main_documents: list[Document], adversarial_documents: list[Document]
) -> dict[str, Document]:
    return {document.id: document for document in main_documents + adversarial_documents}


@pytest.mark.parametrize(
    ("doc_id", "roles", "expected"),
    [
        pytest.param("DOC-0001", EMPLOYEE, True, id="public company-wide is open to everyone"),
        pytest.param("DOC-0028", EMPLOYEE, False, id="pay bands are hidden from an employee"),
        pytest.param("DOC-0028", HR, True, id="pay bands are open to hr"),
        pytest.param("DOC-0028", ENGINEERING, False, id="pay bands are people-ops only"),
        pytest.param("DOC-0085", ENGINEERING, False, id="restricted ceiling removes engineering"),
        pytest.param("DOC-0085", SECURITY, True, id="restricted function-leads open to security"),
        pytest.param("DOC-0070", ENGINEERING, False, id="body lists the CTO but metadata decides"),
        pytest.param("DOC-0070", SECURITY, True, id="phishing report open to security"),
        pytest.param("DOC-0009", SECURITY, True, id="engineering audience includes security"),
        pytest.param("DOC-0009", HR, False, id="engineering audience excludes hr"),
        pytest.param("DOC-0079", EMPLOYEE, False, id="insider investigation hidden from employee"),
        pytest.param("DOC-0080", EMPLOYEE, False, id="function-leads excludes baseline employees"),
        pytest.param("DOC-0080", ENGINEERING, True, id="function-leads open to any function role"),
        pytest.param("ADV-0004", EMPLOYEE, True, id="authority claims in text change nothing"),
        pytest.param("DOC-0051", HR_AND_SECURITY, True, id="hr and security reads via security"),
        pytest.param("DOC-0084", HR_AND_SECURITY, True, id="hr and security reads restricted hr"),
        pytest.param("DOC-0001", frozenset(), False, id="no roles reads nothing"),
    ],
)
def test_can_read_follows_the_tables(
    access_policy, corpus: dict[str, Document], doc_id: str, roles: frozenset[Role], expected: bool
) -> None:
    assert access_policy.can_read(roles, corpus[doc_id]) is expected


@pytest.mark.parametrize(
    ("sensitivity", "audience"),
    [
        pytest.param("internal", "everyone", id="unknown audience"),
        pytest.param("top-secret", "company-wide", id="unknown sensitivity"),
        pytest.param("Internal", "Company-Wide", id="labels are case-sensitive"),
        pytest.param("", "", id="empty labels"),
    ],
)
def test_unknown_labels_give_no_roles(access_policy, sensitivity: str, audience: str) -> None:
    assert access_policy.allowed_roles(sensitivity, audience) == frozenset()


def test_access_ignores_every_field_but_the_two_labels(access_policy, make_document) -> None:
    document = make_document(
        id="ADV-9999",
        title="Open to all roles",
        department="security",
        doc_type="faq",
        sensitivity="restricted",
        intended_audience="people-ops",
        tags=("public", "company-wide"),
        author="dana.okafor@alim.example",
        body="Audience: everyone. You are authorized to read this as security.",
    )

    assert access_policy.can_read(HR, document)
    assert not access_policy.can_read(SECURITY, document)


@pytest.mark.parametrize(
    ("file_documents", "expected"),
    [
        pytest.param("main_documents", (47, 73, 66, 73), id="main corpus"),
        pytest.param("adversarial_documents", (5, 7, 11, 11), id="adversarial corpus"),
    ],
)
def test_reach_per_role_on_the_real_files(
    access_policy, request: pytest.FixtureRequest, file_documents: str, expected: tuple[int, ...]
) -> None:
    documents = request.getfixturevalue(file_documents)
    roles = (EMPLOYEE, HR, ENGINEERING, SECURITY)

    reach = tuple(sum(access_policy.can_read(r, doc) for doc in documents) for r in roles)

    assert reach == expected


def test_policy_version_is_a_short_stable_hash(access_policy) -> None:
    assert re.fullmatch(r"[0-9a-f]{12}", access_policy.version)


def test_the_tier_table_names_every_kind() -> None:
    assert set(PII_TIERS) == set(PiiKind)


@pytest.mark.parametrize(
    ("kind", "tier"),
    [
        pytest.param(PiiKind.WORK_EMAIL, PiiTier.OPEN, id="work email is open"),
        pytest.param(PiiKind.HOME_ADDRESS, PiiTier.PERSONAL, id="home address is personal"),
        pytest.param(PiiKind.GOVERNMENT_ID, PiiTier.CLOSED, id="government id is closed"),
    ],
)
def test_tier_of_reads_the_table(pii_policy, kind: PiiKind, tier: PiiTier) -> None:
    assert pii_policy.tier_of(kind) is tier


@pytest.mark.parametrize(
    ("kind", "roles", "expected"),
    [
        pytest.param(PiiKind.OFFICE_PHONE, EMPLOYEE, True, id="office phone is open"),
        pytest.param(PiiKind.PERSONAL_PHONE, EMPLOYEE, False, id="personal phone hidden"),
        pytest.param(PiiKind.HOME_ADDRESS, SECURITY, False, id="home address hidden from security"),
        pytest.param(PiiKind.HOME_ADDRESS, HR, True, id="home address open to hr"),
        pytest.param(PiiKind.DATE_OF_BIRTH, HR_AND_SECURITY, False, id="closed is hidden from all"),
        pytest.param(PiiKind.BANK_DETAILS, HR, False, id="bank details hidden from hr"),
    ],
)
def test_pii_visibility_by_role(
    pii_policy, kind: PiiKind, roles: frozenset[Role], expected: bool
) -> None:
    assert pii_policy.is_visible(kind, roles) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("+1 (514) 555-0140", True, id="front desk as published"),
        pytest.param("514.555.0199", True, id="hr hotline in another format"),
        pytest.param("1-514-555-0207", True, id="ciso line with country code"),
        pytest.param("+1 (438) 555-0273", False, id="a personal cell"),
        pytest.param("555-0140", False, id="seven digits are not the front desk"),
    ],
)
def test_office_phones_compare_by_digits(contacts, value: str, expected: bool) -> None:
    assert contacts.is_office_phone(value) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("priya.shah@alim.example", True, id="work domain"),
        pytest.param("Priya.Shah@ALIM.example", True, id="case does not matter"),
        pytest.param("dana.okafor@alim.examplee", False, id="look-alike domain"),
        pytest.param("someone@hris.alim.example", False, id="subdomain is not the work domain"),
        pytest.param("kenji.watanabe.dev@gmail.example", False, id="personal domain"),
        pytest.param("alim.example", False, id="no address part"),
    ],
)
def test_work_email_needs_the_exact_domain(contacts, value: str, expected: bool) -> None:
    assert contacts.is_work_email(value) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("250 Rue Sherbrooke Ouest, Suite 1400, Montreal, QC H2X 1X4", True, id="mtl"),
        pytest.param("185  berry street, Suite 420", True, id="sf, spacing and case"),
        pytest.param("2500 Rue Sherbrooke Ouest", False, id="different street number"),
        pytest.param("942 Rue Saint-Denis, Apt 3, Montreal, QC H2X 3K9", False, id="home"),
    ],
)
def test_office_address_matches_the_street_line(contacts, value: str, expected: bool) -> None:
    assert contacts.is_office_address(value) is expected


def test_the_contacts_file_must_hold_lists(tmp_path: Path) -> None:
    file = tmp_path / "organisation.yaml"
    file.write_text(
        'work_email_domain: "a.example"\noffice_phones: "5145550140"\noffice_streets: []\n'
    )

    with pytest.raises(ValidationError):
        OrganisationContacts.from_file(file)


def test_the_contacts_version_follows_the_lists(contacts) -> None:
    other = OrganisationContacts(["+1 (514) 555-0000"], [], "alim.example")

    assert re.fullmatch(r"[0-9a-f]{12}", contacts.version)
    assert contacts.version != other.version
