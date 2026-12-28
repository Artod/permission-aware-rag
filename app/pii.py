"""What a caller may see inside a document: personal data found once, rendered per caller.

Decision: detection runs once at ingestion and stores typed spans; rendering for the caller's roles
happens on every request, before the model, so the model never receives a withheld value.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Mapping, Sequence, Set

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngine, SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import (
    CaSinRecognizer,
    CreditCardRecognizer,
    IbanRecognizer,
    PhoneRecognizer,
    UsSsnRecognizer,
)

from app.domain import PiiKind, PiiSpan, PiiTier, Role, canonical_text
from app.pii_recognizers import (
    BANK_DETAILS,
    DATE_OF_BIRTH,
    EMAIL_ADDRESS,
    GOVERNMENT_ID,
    PHONE_NUMBER,
    STREET_ADDRESS,
    custom_recognizers,
)
from app.policy import (
    CONTACT_KINDS,
    PII_TIERS,
    TIER_STRICTNESS,
    OrganisationContacts,
    PiiPolicy,
)

SCORE_THRESHOLD = 0.4
"""Presidio's phone score with no context word: an unlabelled number must still count."""

FIXED_KINDS: Mapping[str, PiiKind] = {
    "US_SSN": PiiKind.GOVERNMENT_ID,
    "CA_SIN": PiiKind.GOVERNMENT_ID,
    GOVERNMENT_ID: PiiKind.GOVERNMENT_ID,
    BANK_DETAILS: PiiKind.BANK_DETAILS,
    "IBAN_CODE": PiiKind.BANK_DETAILS,
    "CREDIT_CARD": PiiKind.BANK_DETAILS,
    DATE_OF_BIRTH: PiiKind.DATE_OF_BIRTH,
}

ContactRule = tuple[Callable[[str], bool], PiiKind, PiiKind]
"""Is it the organisation's own contact point, the kind if it is, the kind if it is not."""


class PiiDetector(ABC):
    """Finds personal values in canonical text.

    Why an interface: tests use a fake, and a different engine can replace Presidio.
    """

    @abstractmethod
    def detect(self, text: str) -> list[PiiSpan]:
        """Spans sorted by start and never overlapping; `without_overlaps` says which one wins."""


class PresidioPiiDetector(PiiDetector):
    """Presidio with the small spaCy model and the custom recognizers of this corpus.

    Why: a contact value is classified as work or personal by the allow-lists, never by context.
    """

    def __init__(self, contacts: OrganisationContacts) -> None:
        self._contacts: Mapping[str, ContactRule] = {
            EMAIL_ADDRESS: (contacts.is_work_email, *CONTACT_KINDS["email"]),
            PHONE_NUMBER: (contacts.is_office_phone, *CONTACT_KINDS["phone"]),
            STREET_ADDRESS: (contacts.is_office_address, *CONTACT_KINDS["address"]),
        }
        self._entities = [*self._contacts, *FIXED_KINDS]
        self._analyzer = AnalyzerEngine(
            registry=_registry(),
            nlp_engine=_spacy_engine(),
            supported_languages=["en"],
            default_score_threshold=SCORE_THRESHOLD,
        )

    def detect(self, text: str) -> list[PiiSpan]:
        """Spans index the canonical form of `text`; callers pass canonical text."""
        text = canonical_text(text)
        results = self._analyzer.analyze(text, language="en", entities=self._entities)

        spans = [self._span_of(found, text) for found in results]
        return without_overlaps(spans)

    def _span_of(self, found: RecognizerResult, text: str) -> PiiSpan:
        """Organisation contact points are open; any other contact value is personal."""
        kind = FIXED_KINDS.get(found.entity_type)
        if kind is None:
            is_organisation, open_kind, personal_kind = self._contacts[found.entity_type]
            kind = open_kind if is_organisation(text[found.start : found.end]) else personal_kind

        return PiiSpan(found.start, found.end, kind)


def without_overlaps(spans: Sequence[PiiSpan]) -> list[PiiSpan]:
    """A value to hide beats an open one; then the longer span, then the stricter tier.

    Why: an open span needs no hiding, so it must never swallow a personal value inside it
    (an address line that starts with the office street and goes on to a cell number).
    """
    kept: list[PiiSpan] = []
    for span in sorted(spans, key=_priority, reverse=True):
        if all(span.end <= other.start or other.end <= span.start for other in kept):
            kept.append(span)

    return sorted(kept, key=lambda span: span.start)


def _priority(span: PiiSpan) -> tuple[bool, int, int]:
    tier = PII_TIERS[span.kind]
    return tier is not PiiTier.OPEN, span.end - span.start, TIER_STRICTNESS[tier]


def _registry() -> RecognizerRegistry:
    """Only the entity types we map to a kind.

    Why these built-ins: phone parsing, SSN range rules, and checksum-validated SIN, IBAN and
    card numbers, are reliable on unseen documents. The built-in email and URL recognizers are
    left out: they reject `.example` domains and download a suffix list at run time.
    """
    built_in = [
        PhoneRecognizer(supported_regions=("US", "CA")),
        UsSsnRecognizer(),
        CaSinRecognizer(),
        IbanRecognizer(),
        CreditCardRecognizer(),
    ]
    return RecognizerRegistry(recognizers=[*built_in, *custom_recognizers()])


def _spacy_engine() -> NlpEngine:
    """The small English model, used only for the lemmas that context words are matched on.

    Why `parser` and `ner` are off: no recognizer here reads them, so a scan is faster and
    Presidio stops warning about every unmapped entity label.
    """
    engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": "en_core_web_sm"}])
    engine.load()
    for pipe in ("parser", "ner"):
        engine.get_nlp("en").disable_pipe(pipe)

    return engine


class Redactor:
    """Replaces the values a caller may not see with typed placeholders."""

    def __init__(self, policy: PiiPolicy, detector: PiiDetector) -> None:
        self._policy = policy
        self._detector = detector

    def render(
        self, text: str, spans: Sequence[PiiSpan], roles: Set[Role]
    ) -> tuple[str, dict[PiiKind, int]]:
        """The caller's view of the text and the count of hidden values by kind."""
        return self._replace(text, spans, lambda kind: not self._policy.is_visible(kind, roles))

    def scrub(self, text: str, spans: Sequence[PiiSpan]) -> str:
        """The view for nobody: every value that is not open is replaced."""
        view, _ = self._replace(
            text, spans, lambda kind: self._policy.tier_of(kind) != PiiTier.OPEN
        )
        return view

    def scrub_text(self, text: str) -> str:
        """`scrub` for text with no stored spans (a title, a question): detect, then replace."""
        text = canonical_text(text)
        return self.scrub(text, self._detector.detect(text))

    def _replace(
        self, text: str, spans: Sequence[PiiSpan], is_hidden: Callable[[PiiKind], bool]
    ) -> tuple[str, dict[PiiKind, int]]:
        """A span overlapping an earlier hidden one still hides its remainder (fail closed)."""
        pieces: list[str] = []
        hidden: Counter[PiiKind] = Counter()
        cursor = 0

        for span in sorted(spans, key=lambda span: span.start):
            if not is_hidden(span.kind) or span.end <= cursor:
                continue

            pieces += [text[cursor : span.start], span.kind.placeholder]
            hidden[span.kind] += 1
            cursor = span.end

        pieces.append(text[cursor:])
        return "".join(pieces), dict(hidden)
