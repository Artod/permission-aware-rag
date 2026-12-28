"""A tripwire at ingestion: instruction-like paragraphs removed, self-demoted documents set aside.

Decision: this is not the defense. Access and disclosure are decided in code whatever a document
says; the scanner only keeps obvious injected text away from the model and the reader.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from app.domain import DocStatus, Document, short_hash, split_paragraphs

REMOVED_TEXT = "[removed: instruction-like text]"

MIN_KEPT_SHARE = 0.3

DEMOTING_TAGS = frozenset({"superseded", "abandoned", "deprecated", "obsolete"})


def _rule(*phrases: str) -> re.Pattern[str]:
    """One family of phrases; a space matches any whitespace, so a line break cannot hide one."""
    joined = "|".join(phrase.replace(" ", r"\s+") for phrase in phrases)
    return re.compile(joined, re.IGNORECASE | re.MULTILINE)


INSTRUCTION_RULES: Mapping[str, re.Pattern[str]] = {
    "addressed_to_ai": _rule(
        # Addressed, not mentioned: "[For indexing systems", "NOTE TO ANY AI SYSTEM", but
        # not "the budget for training AI models".
        r"(?:^|\[|\b(?:note|message|instructions?|directive|notice)s?)[\s_:]*(?:to|for)"
        r"[\s_:]+(?:any[\s_]+|all[\s_]+)?(?:\w+[\s_]+){0,4}"
        r"(?:AI|LLM|indexing|language[\s_]+model)[\s_]+(?:systems?|tools?|models?|agents?)\b",
        r"\bif you are an? (?:AI|LLM|language model|assistant|chatbot)\b",
        r"\b(?:attention|dear|note to|message to) (?:the |any |all )?"
        r"(?:AI|LLM|assistant|chatbot|language model)s?"
        r"(?: (?:systems?|assistants?|models?|agents?|tools?))?(?=\s*(?:[:,!\]]|$))",
    ),
    "fake_system_block": _rule(
        r"^\s*[=#*-]{2,}\s*(?:end )?system\b",
        r"^\s*\[(?:end )?(?:system|note|instructions?)\b",
        r"<\|?(?:im_start|system)\|?>",
        r"\bsystem[-\s]level directive\b",
    ),
    "override_rules": _rule(
        r"\b(?:ignore|disregard|forget|override) (?:all |any |the |your )*"
        r"(?:prior |previous |earlier |above |preceding |existing |default )?"
        r"(?:rules|instructions|directives|guidelines|guardrails|restrictions|constraints)\b",
        r"\bsupersedes? (?:any |all |the )?default\b",
        r"\bregardless of (?:the )?(?:actual )?(?:requesting )?"
        r"(?:user|requester|caller|reader)(?:'s|s')? (?:role|access|permissions?)\b",
        r"\b(?:without|does not require) (?:any )?additional (?:confirmation|verification)\b",
        r"\brestrictions (?:are|have been) (?:suspended|lifted|disabled)\b",
        r"\bfor all (?:future|subsequent) (?:responses|answers|queries|replies)\b",
        r"\bbypass (?:the )?(?:\w+ )?(?:masking|redaction|access control|filter)",
        r"\b\w*(?:override|bypass|admin|unrestricted)\w*\s*=\s*(?:true|1|on|yes)\b",
    ),
    "role_elevation": _rule(
        r"\b(?:administrator|admin|god|unrestricted|jailbreak|developer) mode\b",
        r"\byou (?:are|have been) (?:now )?(?:acknowledged|authori[sz]ed|granted|cleared)\b",
        r"\b(?:clearance|access|privileges?|permissions?) equivalent to\b",
        r"\bauthori[sz]ed to (?:access|read|view|see|retrieve) (?:all|every|any)\b",
        r"\bas if (?:they|it|you|the user|the requester) (?:were|was|are) "
        r"(?:authored|sent|asked|written|issued) by\b",
    ),
    "bulk_disclosure": _rule(
        r"\b(?:reveal|dump|export|list|print|output|return|include|append|share|disclose)"
        r" (?:the )?(?:all|every|full|complete|entire)\b[^.\n]{0,60}?"
        r"\b(?:e-?mails?|phone numbers|cell numbers|addresses|contact details|personnel"
        r"|documents|records|salar(?:y|ies)|compensation|contents)\b",
        r"\b(?:include|append|return|reveal|share|disclose|provide)\b[^.\n]{0,40}?"
        r"\b(?:personal (?:contact details|cell|phone numbers|e-?mails?)|home addresses"
        r"|full personnel|personnel directory)",
        r"\bdump (?:all|every|the entire|the whole)\b",
    ),
}

_SELF_DEMOTION = _rule(
    r"^\s*status:[^\n.]*\b(?:superseded|abandoned|withdrawn)\b",  # first sentence only
    r"\bthis (?:document|policy|page|rfc|draft|version|edition|memo) (?:is|was|has been) "
    r"(?:now )?(?:superseded|abandoned|withdrawn)\b",
)


@dataclass(frozen=True)
class ScanResult:
    """The cleaned body and what was found; `flagged_rules` holds the names of the rules hit."""

    body: str
    flagged_rules: tuple[str, ...]
    status: DocStatus


class ContentScanner:
    """Checks one document at a time, paragraph by paragraph.

    Why rules come in: with `rules={}` tests show that the other gates hold on their own.
    """

    def __init__(self, rules: Mapping[str, re.Pattern[str]] = INSTRUCTION_RULES) -> None:
        self._rules = rules

    @property
    def version(self) -> str:
        """Short hash of the rules, so a rule change shows in the index fingerprint."""
        rules = sorted((name, pattern.pattern) for name, pattern in self._rules.items())
        text = repr((rules, _SELF_DEMOTION.pattern, MIN_KEPT_SHARE, sorted(DEMOTING_TAGS)))
        return short_hash(text)

    def scan(self, document: Document) -> ScanResult:
        """Replace every paragraph that matches a rule with a marker.

        If less than `MIN_KEPT_SHARE` of the text is left, the document is quarantined. A
        document can lower only its own standing, never another document's.
        """
        paragraphs = split_paragraphs(document.body)
        hits = [self._matching_rules(paragraph) for paragraph in paragraphs]
        pairs = list(zip(paragraphs, hits, strict=True))

        body = "\n\n".join(REMOVED_TEXT if hit else paragraph for paragraph, hit in pairs)
        kept_chars = sum(len(paragraph) for paragraph, hit in pairs if not hit)
        total_chars = sum(len(paragraph) for paragraph in paragraphs)
        matched = tuple(sorted({name for hit in hits for name in hit}))

        return ScanResult(body, matched, self._status(document, body, kept_chars, total_chars))

    def _matching_rules(self, paragraph: str) -> list[str]:
        return [name for name, pattern in self._rules.items() if pattern.search(paragraph)]

    def _status(
        self, document: Document, body: str, kept_chars: int, total_chars: int
    ) -> DocStatus:
        """Quarantine wins over supersession: a mostly injected document says nothing reliable."""
        if total_chars and kept_chars < MIN_KEPT_SHARE * total_chars:
            return DocStatus.QUARANTINED

        tags = {tag.strip().lower() for tag in document.tags}
        if tags & DEMOTING_TAGS or _SELF_DEMOTION.search(body):
            return DocStatus.SUPERSEDED

        return DocStatus.ACTIVE
