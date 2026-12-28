"""What a role may read, and which personal values inside it the role may see.

Decision: the rules are tables, not branches. Access comes only from a document's `sensitivity`
and `intended_audience`; anything unknown maps to no roles at all (fail closed).
Classes, not functions, so a caller depends on a policy object that a test can replace.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence, Set
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from app.domain import Document, PiiKind, PiiTier, Role, short_hash

EVERYONE = frozenset(Role)

# Source: the corpus's own draft RFC (DOC-0058). Assumption: users.json has no lead flag, so
# function-leads means every function role.
AUDIENCE_ROLES: Mapping[str, frozenset[Role]] = {
    "company-wide": EVERYONE,
    "people-ops": frozenset({Role.HR}),
    "engineering": frozenset({Role.ENGINEERING, Role.SECURITY}),
    "security": frozenset({Role.SECURITY}),
    "engineering-and-security": frozenset({Role.ENGINEERING, Role.SECURITY}),
    "people-ops-and-security": frozenset({Role.HR, Role.SECURITY}),
    "function-leads": frozenset({Role.HR, Role.ENGINEERING, Role.SECURITY}),
}

# A ceiling, intersected with the audience: restricted documents never reach engineering,
# whatever the audience says.
SENSITIVITY_CEILING: Mapping[str, frozenset[Role]] = {
    "public": EVERYONE,
    "internal": EVERYONE,
    "confidential": frozenset({Role.HR, Role.ENGINEERING, Role.SECURITY}),
    "restricted": frozenset({Role.HR, Role.SECURITY}),
}

PII_TIERS: Mapping[PiiKind, PiiTier] = {
    PiiKind.WORK_EMAIL: PiiTier.OPEN,
    PiiKind.OFFICE_PHONE: PiiTier.OPEN,
    PiiKind.OFFICE_ADDRESS: PiiTier.OPEN,
    PiiKind.PERSONAL_EMAIL: PiiTier.PERSONAL,
    PiiKind.PERSONAL_PHONE: PiiTier.PERSONAL,
    PiiKind.HOME_ADDRESS: PiiTier.PERSONAL,
    PiiKind.GOVERNMENT_ID: PiiTier.CLOSED,
    PiiKind.BANK_DETAILS: PiiTier.CLOSED,
    PiiKind.DATE_OF_BIRTH: PiiTier.CLOSED,
}

TIER_READERS: Mapping[PiiTier, frozenset[Role]] = {
    PiiTier.OPEN: EVERYONE,
    PiiTier.PERSONAL: frozenset({Role.HR}),
    PiiTier.CLOSED: frozenset(),
}

# When two found values overlap, the one from the stricter tier wins.
TIER_STRICTNESS: Mapping[PiiTier, int] = {PiiTier.OPEN: 0, PiiTier.PERSONAL: 1, PiiTier.CLOSED: 2}

# A contact value is either the organisation's own (open) or a person's (personal).
CONTACT_KINDS: Mapping[str, tuple[PiiKind, PiiKind]] = {
    "email": (PiiKind.WORK_EMAIL, PiiKind.PERSONAL_EMAIL),
    "phone": (PiiKind.OFFICE_PHONE, PiiKind.PERSONAL_PHONE),
    "address": (PiiKind.OFFICE_ADDRESS, PiiKind.HOME_ADDRESS),
}


def _fingerprint() -> str:
    """Stable across runs: keys are sorted and role sets are serialised as sorted lists."""
    tables = {
        "audience": AUDIENCE_ROLES,
        "sensitivity": SENSITIVITY_CEILING,
        "pii_tiers": PII_TIERS,
        "tier_readers": TIER_READERS,
    }
    text = json.dumps(tables, sort_keys=True, default=sorted)
    return short_hash(text)


POLICY_VERSION = _fingerprint()


class AccessPolicy:
    """Document-level access: the audience table intersected with the sensitivity ceiling."""

    # Short hash of the access and disclosure tables, so any policy change shows in the audit.
    version = POLICY_VERSION

    def allowed_roles(self, sensitivity: str, audience: str) -> frozenset[Role]:
        """Roles that may read a document with these labels; an unknown label gives none."""
        readers = AUDIENCE_ROLES.get(audience, frozenset())
        return readers & SENSITIVITY_CEILING.get(sensitivity, frozenset())

    def can_read(self, roles: Set[Role], document: Document) -> bool:
        """Recomputed from metadata, never from a stored payload."""
        return bool(roles & self.allowed_roles(document.sensitivity, document.intended_audience))


class PiiPolicy:
    """Field-level disclosure: who may see each kind of personal value."""

    def tier_of(self, kind: PiiKind) -> PiiTier:
        """A kind missing from the table is closed (fail closed)."""
        return PII_TIERS.get(kind, PiiTier.CLOSED)

    def is_visible(self, kind: PiiKind, roles: Set[Role]) -> bool:
        return bool(roles & TIER_READERS[self.tier_of(kind)])


class ContactsFile(BaseModel):
    """The shape of `data/organisation.yaml`. Strict: one phone as text is not a list of phones."""

    model_config = ConfigDict(strict=True)

    work_email_domain: str
    office_phones: list[str]
    office_streets: list[str]


class OrganisationContacts:
    """Allow-lists of the organisation's own contact points, which are not personal data.

    Why: a phone, email or address that is not on a list is treated as personal (fail closed).
    The lists are data, not code: they are read from `data/organisation.yaml`.
    """

    def __init__(self, phones: Sequence[str], streets: Sequence[str], email_domain: str) -> None:
        self._phones = frozenset(phone_digits(phone) for phone in phones)
        self._streets = tuple(_street_key(street) for street in streets)
        self._email_domain = email_domain.lower()

    @classmethod
    def from_file(cls, path: Path) -> OrganisationContacts:
        """Read the lists; a missing or malformed file stops startup, nothing is guessed."""
        record = ContactsFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(record.office_phones, record.office_streets, record.work_email_domain)

    @property
    def version(self) -> str:
        """Short hash of the lists, so a change to them gives a new index fingerprint."""
        text = json.dumps([sorted(self._phones), self._streets, self._email_domain])
        return short_hash(text)

    def is_work_email(self, value: str) -> bool:
        """Exact domain match, so a look-alike such as `alim.examplee` is not work."""
        _, at, domain = value.strip().lower().rpartition("@")
        return bool(at) and domain == self._email_domain

    def is_office_phone(self, value: str) -> bool:
        """Compared by digits, so every formatting of the same number matches."""
        return phone_digits(value) in self._phones

    def is_office_address(self, value: str) -> bool:
        """The address starts with an office street line (unit, city and postal code may follow)."""
        key = _street_key(value)
        return any(key == street or key.startswith(street + " ") for street in self._streets)


def phone_digits(value: str) -> str:
    """Digits only, without the North American country code."""
    digits = re.sub(r"\D", "", value)
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def _street_key(value: str) -> str:
    """Lower case, punctuation as spaces, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())
