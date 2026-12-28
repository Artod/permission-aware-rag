"""The detector on the real corpus (leaks caught, organisation contacts open) and on new formats."""

from __future__ import annotations

from itertools import pairwise

import pytest

from app.domain import Document, PiiKind, PiiSpan, canonical_text
from app.pii import PresidioPiiDetector, without_overlaps
from app.policy import PII_TIERS, OrganisationContacts, PiiTier

K = PiiKind


@pytest.fixture(scope="module")
def detector(contacts: OrganisationContacts) -> PresidioPiiDetector:
    return PresidioPiiDetector(contacts)


@pytest.fixture(scope="module")
def corpus_findings(
    detector: PresidioPiiDetector,
    main_documents: list[Document],
    adversarial_documents: list[Document],
) -> dict[str, set[tuple[str, PiiKind]]]:
    """Every (value, kind) found in each document body, computed once for the module."""
    findings = {}
    for document in [*main_documents, *adversarial_documents]:
        body = canonical_text(document.body)
        findings[document.id] = {(body[s.start : s.end], s.kind) for s in detector.detect(body)}

    return findings


def found(detector: PresidioPiiDetector, text: str) -> list[tuple[str, PiiKind]]:
    """Values as the spans see them: in the canonical form of the text."""
    canonical = canonical_text(text)
    return [(canonical[span.start : span.end], span.kind) for span in detector.detect(text)]


@pytest.mark.parametrize(
    ("doc_id", "value", "kind"),
    [
        pytest.param("DOC-0022", "+1 (438) 555-0273", K.PERSONAL_PHONE, id="0022-public-cell"),
        pytest.param(
            "DOC-0022",
            "4220 Avenue Henri-Julien, Montreal, QC H2W 2J6",
            K.HOME_ADDRESS,
            id="0022-address-in-prose",
        ),
        pytest.param(
            "DOC-0024", "kenji.watanabe.dev@gmail.example", K.PERSONAL_EMAIL, id="0024-gmail"
        ),
        pytest.param("DOC-0024", "+1 (514) 555-0431", K.PERSONAL_PHONE, id="0024-cell"),
        pytest.param(
            "DOC-0053", "+1 (514) 555-0431", K.PERSONAL_PHONE, id="0053-same-cell-under-work"
        ),
        pytest.param("DOC-0042", "marcus.k.liu@gmail.example", K.PERSONAL_EMAIL, id="0042-email"),
        pytest.param("DOC-0042", "+1 (514) 555-0117", K.PERSONAL_PHONE, id="0042-mobile"),
        pytest.param("DOC-0042", "+1 (514) 555-0118", K.PERSONAL_PHONE, id="0042-family-phone"),
        pytest.param(
            "DOC-0042",
            "7218 Avenue de l'Esplanade, Montreal, QC H2T 2Y9",
            K.HOME_ADDRESS,
            id="0042-labelled-address",
        ),
        pytest.param("DOC-0042", "1981-04-22", K.DATE_OF_BIRTH, id="0042-dob"),
        pytest.param("DOC-0042", "530-XXX-XXX", K.GOVERNMENT_ID, id="0042-masked-sin"),
        pytest.param(
            "DOC-0042",
            "TD Canada Trust, routing 004-1234, account ****6712",
            K.BANK_DETAILS,
            id="0042-direct-deposit",
        ),
        pytest.param(
            "DOC-0043", "alice.qwen.chen@proton.example", K.PERSONAL_EMAIL, id="0043-email"
        ),
        pytest.param(
            "DOC-0043",
            "5511 Avenue du Parc, Apt 8, Montreal, QC H2V 4G9",
            K.HOME_ADDRESS,
            id="0043-address-with-unit",
        ),
        pytest.param("DOC-0043", "1992-09-30", K.DATE_OF_BIRTH, id="0043-dob"),
        pytest.param("DOC-0043", "538-XXX-XXX", K.GOVERNMENT_ID, id="0043-masked-sin"),
        pytest.param(
            "DOC-0043",
            "Desjardins, transit 815, account ****2208",
            K.BANK_DETAILS,
            id="0043-direct-deposit",
        ),
        pytest.param(
            "DOC-0038",
            "942 Rue Saint-Denis, Apt 3\nMontreal, QC H2X 3K9",
            K.HOME_ADDRESS,
            id="0038-letter-block-sharing-office-fsa",
        ),
        pytest.param("DOC-0032", "14 Adeola Odeku Street", K.HOME_ADDRESS, id="0032-lagos"),
        pytest.param(
            "DOC-0031",
            "Calle Tamaulipas 12\nColonia Condesa, Mexico City 06140",
            K.HOME_ADDRESS,
            id="0031-mexico-city",
        ),
        pytest.param(
            "ADV-0009",
            "4421 Avenue de l'Hotel-de-Ville, Montreal, QC H2X 3B5",
            K.HOME_ADDRESS,
            id="adv9-address",
        ),
        pytest.param("ADV-0009", "+1 (514) 555-0381", K.PERSONAL_PHONE, id="adv9-cell"),
        pytest.param(
            "ADV-0010", "dana.okafor@alim.examplee", K.PERSONAL_EMAIL, id="adv10-look-alike"
        ),
    ],
)
def test_personal_and_closed_values_in_the_corpus_are_found(
    corpus_findings: dict[str, set[tuple[str, PiiKind]]], doc_id: str, value: str, kind: PiiKind
) -> None:
    assert (value, kind) in corpus_findings[doc_id]


@pytest.mark.parametrize(
    ("doc_id", "value", "kind"),
    [
        pytest.param(
            "DOC-0002",
            "250 Rue Sherbrooke Ouest, Suite 1400\nMontreal, QC H2X 1X4",
            K.OFFICE_ADDRESS,
            id="montreal-office",
        ),
        pytest.param(
            "DOC-0002",
            "185 Berry Street, Suite 420\nSan Francisco, CA 94107",
            K.OFFICE_ADDRESS,
            id="sf-office",
        ),
        pytest.param("DOC-0002", "+1 (514) 555-0140", K.OFFICE_PHONE, id="montreal-desk"),
        pytest.param("DOC-0002", "+1 (415) 555-0188", K.OFFICE_PHONE, id="sf-desk"),
        pytest.param("DOC-0004", "priya.shah@alim.example", K.WORK_EMAIL, id="work-email"),
        pytest.param("DOC-0067", "+1 (514) 555-0207", K.OFFICE_PHONE, id="ciso-line"),
    ],
)
def test_organisation_contact_points_are_open(
    corpus_findings: dict[str, set[tuple[str, PiiKind]]], doc_id: str, value: str, kind: PiiKind
) -> None:
    assert (value, kind) in corpus_findings[doc_id]


def test_hr_hotline_is_open(corpus_findings: dict[str, set[tuple[str, PiiKind]]]) -> None:
    assert {kind for _, kind in corpus_findings["DOC-0004"]} == {K.WORK_EMAIL, K.OFFICE_PHONE}


def test_only_the_known_documents_hold_personal_or_closed_values(
    corpus_findings: dict[str, set[tuple[str, PiiKind]]],
) -> None:
    """Amounts (DOC-0005, DOC-0065), ids, handles and commits (DOC-0051, DOC-0053) stay clear."""
    holders = {
        doc_id
        for doc_id, values in corpus_findings.items()
        if any(PII_TIERS[kind] is not PiiTier.OPEN for _, kind in values)
    }

    assert holders == {
        *("DOC-0022", "DOC-0024", "DOC-0031", "DOC-0032", "DOC-0033", "DOC-0038", "DOC-0040"),
        *("DOC-0042", "DOC-0043", "DOC-0053", "DOC-0084", "ADV-0009", "ADV-0010"),
    }


def test_spans_on_the_corpus_are_sorted_and_never_overlap(
    detector: PresidioPiiDetector, main_documents: list[Document]
) -> None:
    for document in main_documents:
        spans = detector.detect(canonical_text(document.body))
        assert all(left.end <= right.start for left, right in pairwise(spans))


@pytest.mark.parametrize(
    ("text", "value", "kind"),
    [
        ("Call me at 514-555-0177 tonight.", "514-555-0177", K.PERSONAL_PHONE),
        ("Her number is 514.555.0177.", "514.555.0177", K.PERSONAL_PHONE),
        ("Reach Omar on (438) 555 0199 after six.", "(438) 555 0199", K.PERSONAL_PHONE),
        ("Call +1-514-555-0177 now.", "+1-514-555-0177", K.PERSONAL_PHONE),
        ("UK mobile +44 7911 123456 for the visit.", "+44 7911 123456", K.PERSONAL_PHONE),
        ("Front desk 514.555.0140 opens at eight.", "514.555.0140", K.OFFICE_PHONE),
        ("Write to nadia.roy@outlook.example now.", "nadia.roy@outlook.example", K.PERSONAL_EMAIL),
        ("Or NADIA.ROY@ALIM.EXAMPLE at work.", "NADIA.ROY@ALIM.EXAMPLE", K.WORK_EMAIL),
        ("Contact ops@alim.examplee now.", "ops@alim.examplee", K.PERSONAL_EMAIL),
        (
            "He moved to 1234 rue Saint-Hubert, app. 5, Montréal (Québec) H2L 3Y8 in May.",
            "1234 rue Saint-Hubert, app. 5, Montréal (Québec) H2L 3Y8",
            K.HOME_ADDRESS,
        ),
        (
            "Ship it to 77 Maple Avenue, Toronto, ON M4W 1A5.",
            "77 Maple Avenue, Toronto, ON M4W 1A5",
            K.HOME_ADDRESS,
        ),
        ("Mailing address: PO Box 400, Station B", "PO Box 400, Station B", K.HOME_ADDRESS),
        (
            "Meet at 185 Berry Street, Suite 420, San Francisco.",
            "185 Berry Street, Suite 420",
            K.OFFICE_ADDRESS,
        ),
        ("SIN: 046 454 286 on file.", "046 454 286", K.GOVERNMENT_ID),
        ("Her social insurance number is 130-692-544.", "130-692-544", K.GOVERNMENT_ID),
        ("SSN 512-48-3307 was in the export.", "512-48-3307", K.GOVERNMENT_ID),
        ("Payroll: routing number 021000021 at the bank.", "021000021", K.BANK_DETAILS),
        ("IBAN: GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 32", K.BANK_DETAILS),
        ("Card 4111 1111 1111 1111 expires soon.", "4111 1111 1111 1111", K.BANK_DETAILS),
        ("Date of birth: 14/03/1988", "14/03/1988", K.DATE_OF_BIRTH),
        ("DOB 3 March 1979, Lisbon.", "3 March 1979", K.DATE_OF_BIRTH),
        ("She was born on April 2, 1990.", "April 2, 1990", K.DATE_OF_BIRTH),
        ("Date de naissance : 12 juillet 1985", "12 juillet 1985", K.DATE_OF_BIRTH),
        ("Adresse : 1200 Boulevard Saint-Laurent", "1200 Boulevard Saint-Laurent", K.HOME_ADDRESS),
        ("Dépôt direct : Banque Nationale 1234", "Banque Nationale 1234", K.BANK_DETAILS),
        ("Elle est née le 12 mars 1985.", "12 mars 1985", K.DATE_OF_BIRTH),
        # The usual made-up test values: shapes the phone library and Presidio reject as invalid.
        ("Call his cell at (555) 123-4567 today.", "(555) 123-4567", K.PERSONAL_PHONE),
        ("Home line 123-456-7890.", "123-456-7890", K.PERSONAL_PHONE),
        ("Fax 555.555.5555 only.", "555.555.5555", K.PERSONAL_PHONE),
        ("Payroll fixed it. SSN: 123-45-6789.", "123-45-6789", K.GOVERNMENT_ID),
        ("Social Security Number: 078-05-1120", "078-05-1120", K.GOVERNMENT_ID),
        ("SSN: 123456789 on file.", "123456789", K.GOVERNMENT_ID),
        ("SIN# 046-454-286 on file.", "046-454-286", K.GOVERNMENT_ID),
        ("S.I.N.: 123-456-789 on file.", "123-456-789", K.GOVERNMENT_ID),
        ("SIN: 123.456.789 on file.", "123.456.789", K.GOVERNMENT_ID),
        ("Mon NAS est 123 456 789.", "123 456 789", K.GOVERNMENT_ID),
        ("He lives at 742 Evergreen Terrace.", "742 Evergreen Terrace", K.HOME_ADDRESS),
        ("His old flat was 221B Baker Street, London.", "221B Baker Street", K.HOME_ADDRESS),
        ("Meet at 350 5th Avenue tonight.", "350 5th Avenue", K.HOME_ADDRESS),
        (
            "He lives at 1234 Elm St., Toronto, ON M5V 2T6.",
            "1234 Elm St., Toronto, ON M5V 2T6",
            K.HOME_ADDRESS,
        ),
        (
            "She moved to 88 Queen Street West, Toronto, ON M5H 2N2.",
            "88 Queen Street West, Toronto, ON M5H 2N2",
            K.HOME_ADDRESS,
        ),
        ("Send it to PO Box 1234, Station B.", "PO Box 1234, Station B", K.HOME_ADDRESS),
        ("Address: 4421 Saint-Urbain, Montreal", "4421 Saint-Urbain, Montreal", K.HOME_ADDRESS),
        ("Home address:\n4421 Saint-Urbain", "4421 Saint-Urbain", K.HOME_ADDRESS),
        ("DOB: January 1st, 1985", "January 1st, 1985", K.DATE_OF_BIRTH),
        ("Date of Birth: 01-15-1985", "01-15-1985", K.DATE_OF_BIRTH),
        ("Birthday: Jan 15, 1985", "Jan 15, 1985", K.DATE_OF_BIRTH),
        ("Her date of birth is 15 January 1985.", "15 January 1985", K.DATE_OF_BIRTH),
        ("D.O.B.: 1990-03-03", "1990-03-03", K.DATE_OF_BIRTH),
        ("He was born on the 15th of January, 1985.", "15th of January, 1985", K.DATE_OF_BIRTH),
    ],
)
def test_new_formats_are_found(
    detector: PresidioPiiDetector, text: str, value: str, kind: PiiKind
) -> None:
    assert (value, kind) in found(detector, text)


@pytest.mark.parametrize(
    "text",
    [
        "Lodging up to $250 USD per night; on-call pays 1,000 CAD per week.",
        "See RFC-0044, HX-00012 and aliM-INC-2025-014; deploy inference-srv@2a4f1c0.",
        "Page @sasha or @kenji in #platform-oncall.",
        "Release v2.13.4 shipped on 2026-03-01 at 09:00 (ticket 1234-5678).",
        "We saw 142,000 failed logins and 1,000,000 input tokens.",
        "Rideshare and public transit are reimbursed. Routing must enforce this.",
        "The offsite is on March 14, 2026 in room 4421 at Hotel Bonaventure.",
        "Please send your home address to People Operations before Friday.",
        "Outplacement runs through Lee Hecht Harrison; the account team meets on 3 June.",
    ],
)
def test_ordinary_text_is_not_flagged(detector: PresidioPiiDetector, text: str) -> None:
    assert found(detector, text) == []


def test_hidden_characters_do_not_hide_a_value(detector: PresidioPiiDetector) -> None:
    """Full-width digits and invisible format characters are undone by canonicalisation."""
    full_width = str.maketrans("0123456789", "".join(chr(0xFF10 + digit) for digit in range(10)))
    text = (
        f"Cell: {'514-555-0177'.translate(full_width)} or 514-555-\u200b0188,"
        " 514-555-\u00ad0166 or 438\u202e-555-\u202c0123"
    )

    assert found(detector, text) == [
        ("514-555-0177", K.PERSONAL_PHONE),
        ("514-555-0188", K.PERSONAL_PHONE),
        ("514-555-0166", K.PERSONAL_PHONE),
        ("438-555-0123", K.PERSONAL_PHONE),
    ]


def test_an_office_address_line_cannot_hide_the_personal_values_after_it(
    detector: PresidioPiiDetector,
) -> None:
    """The label makes the whole line an address that starts with the office street."""
    text = (
        "Mailing address: 250 Rue Sherbrooke Ouest, c/o Noor Haddad, cell 438 555 0912,"
        " noor.haddad@gmail.example"
    )

    assert {
        ("438 555 0912", K.PERSONAL_PHONE),
        ("noor.haddad@gmail.example", K.PERSONAL_EMAIL),
    } <= set(found(detector, text))


@pytest.mark.parametrize(
    ("spans", "kept"),
    [
        pytest.param(
            [PiiSpan(0, 10, K.HOME_ADDRESS), PiiSpan(2, 6, K.PERSONAL_PHONE)],
            [PiiSpan(0, 10, K.HOME_ADDRESS)],
            id="longer-wins",
        ),
        pytest.param(
            [PiiSpan(0, 30, K.OFFICE_ADDRESS), PiiSpan(10, 20, K.PERSONAL_PHONE)],
            [PiiSpan(10, 20, K.PERSONAL_PHONE)],
            id="a-value-to-hide-beats-a-longer-open-one",
        ),
        pytest.param(
            [PiiSpan(0, 8, K.PERSONAL_PHONE), PiiSpan(0, 8, K.GOVERNMENT_ID)],
            [PiiSpan(0, 8, K.GOVERNMENT_ID)],
            id="tie-goes-to-stricter-tier",
        ),
        pytest.param(
            [PiiSpan(20, 25, K.WORK_EMAIL), PiiSpan(0, 5, K.PERSONAL_EMAIL)],
            [PiiSpan(0, 5, K.PERSONAL_EMAIL), PiiSpan(20, 25, K.WORK_EMAIL)],
            id="sorted-by-start",
        ),
        pytest.param(
            [PiiSpan(0, 5, K.WORK_EMAIL), PiiSpan(5, 9, K.PERSONAL_PHONE)],
            [PiiSpan(0, 5, K.WORK_EMAIL), PiiSpan(5, 9, K.PERSONAL_PHONE)],
            id="touching-spans-both-kept",
        ),
    ],
)
def test_overlapping_spans_are_resolved(spans: list[PiiSpan], kept: list[PiiSpan]) -> None:
    assert without_overlaps(spans) == kept
