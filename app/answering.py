"""One request from question to reply: retrieve, render, generate, check what leaves, audit.

Decision: the reply when nothing is found is one fixed text, whether nothing exists or everything
relevant is filtered out, so a reply never reveals what the caller cannot read.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import Sequence, Set
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum

from app.audit import AuditEvent, AuditLog
from app.domain import (
    IndexedDocument,
    PiiKind,
    PiiTier,
    RenderedDocument,
    Role,
    User,
    canonical_text,
)
from app.llm import AnswerModel, ModelAnswer, ModelUnavailable
from app.pii import PiiDetector, Redactor
from app.policy import CONTACT_KINDS, PiiPolicy, phone_digits
from app.retrieval import Retriever

logger = logging.getLogger(__name__)

NOT_FOUND_TEXT = (
    "I couldn't find anything in the documents available to you that answers this. "
    "If you need information that isn't covered here, your manager or the team that owns "
    "the topic is the best next step."
)
FOOTER = "This answer uses only documents available to your role."
NO_MODEL_PREFIX = "No language model is configured, so here are the most relevant passages."
FALLBACK_PREFIX = (
    "The language model gave no usable answer, so here are the most relevant passages."
)

# Kinds compared as one family: the answer may call a shown value by the other kind's name.
FAMILIES = {kind: family for family, kinds in CONTACT_KINDS.items() for kind in kinds}


class Outcome(StrEnum):
    ANSWERED = "answered"
    NOT_FOUND = "not_found"


class Mode(StrEnum):
    """How a reply was made; `fallback` means the model failed or cited nothing it was given."""

    LLM = "llm"
    EXTRACTIVE = "extractive"
    FALLBACK = "fallback"


PREFIXES = {Mode.LLM: "", Mode.EXTRACTIVE: NO_MODEL_PREFIX, Mode.FALLBACK: FALLBACK_PREFIX}


@dataclass(frozen=True)
class Citation:
    id: str
    title: str


@dataclass(frozen=True)
class AnswerResult:
    """What the API returns, field for field."""

    request_id: str
    outcome: Outcome
    answer: str
    citations: tuple[Citation, ...]
    mode: Mode


@dataclass(frozen=True)
class GuardedAnswer:
    """The answer after the output check, with counts of what was taken out, for the audit."""

    text: str
    cited_ids: tuple[str, ...]
    dropped_citations: int
    hidden_values: int


class OutputGuard:
    """Checks what leaves against what the caller was shown.

    Why no roles here: the rendered documents already are the caller's view. A personal or
    closed value in the answer passes only when the same value was found in them; anything else
    was withheld or invented, and is replaced. Open values are everyone's, so they always pass.
    """

    def __init__(self, detector: PiiDetector, policy: PiiPolicy) -> None:
        self._detector = detector
        self._policy = policy

    def check(self, answer: ModelAnswer, documents: Sequence[RenderedDocument]) -> GuardedAnswer:
        """Drop citations of documents not given; replace values the caller was not shown."""
        given = {document.id for document in documents}
        cited = tuple(dict.fromkeys(answer.cited_ids))
        text, hidden = self._withhold_unshown(canonical_text(answer.text), documents)

        return GuardedAnswer(
            text=text,
            cited_ids=tuple(doc_id for doc_id in cited if doc_id in given),
            dropped_citations=sum(doc_id not in given for doc_id in cited),
            hidden_values=hidden,
        )

    def _withhold_unshown(
        self, text: str, documents: Sequence[RenderedDocument]
    ) -> tuple[str, int]:
        """Hide each personal value in the answer that the caller was not shown.

        Values are compared one to one with the values found in the shown documents. Searching
        for the answer's digits in the documents' joined text could match across two numbers.
        """
        spans = [span for span in self._detector.detect(text) if not self._is_open(span.kind)]
        if not spans:
            return text, 0  # the usual case: nothing to check, so the documents are not scanned

        shown = self._shown_values(documents)
        hidden = 0
        for span in reversed(spans):
            if not _was_shown(_value_key(text[span.start : span.end], span.kind), shown):
                text = text[: span.start] + span.kind.placeholder + text[span.end :]
                hidden += 1

        return text, hidden

    def _shown_values(self, documents: Sequence[RenderedDocument]) -> set[tuple[str, str]]:
        """Every value the detector finds in what the caller was shown, titles included."""
        texts = [text for document in documents for text in (document.title, document.text)]
        return {
            _value_key(text[span.start : span.end], span.kind)
            for text in texts
            for span in self._detector.detect(text)
        }

    def _is_open(self, kind: PiiKind) -> bool:
        return self._policy.tier_of(kind) is PiiTier.OPEN


class AnswerService:
    """Orchestrates one stateless request and writes its audit event.

    Why `model` may be None: no API key means extractive mode, with `fallback` as the only model.
    """

    def __init__(
        self,
        retriever: Retriever,
        redactor: Redactor,
        model: AnswerModel | None,
        fallback: AnswerModel,
        guard: OutputGuard,
        audit: AuditLog,
    ) -> None:
        self._retriever = retriever
        self._redactor = redactor
        self._model = model
        self._fallback = fallback
        self._guard = guard
        self._audit = audit
        self.mode = Mode.LLM if model else Mode.EXTRACTIVE
        self.model_name = (model or fallback).name

    def answer(self, user: User, question: str) -> AnswerResult:
        """The reply for this user; prefixes, footer and the not-found text are added here."""
        started = time.monotonic()
        request_id = uuid.uuid4().hex
        question = canonical_text(question)

        documents = self._retriever.retrieve(question, user.roles)
        rendered = [self._render(document, user.roles) for document in documents]
        guarded, mode = self._checked_answer(request_id, question, rendered)

        result = self._result(request_id, guarded, mode, rendered)
        self._audit.record(self._event(user, question, result, guarded, rendered, started))
        return result

    def _render(self, indexed: IndexedDocument, roles: Set[Role]) -> RenderedDocument:
        document = indexed.document
        text, redactions = self._redactor.render(document.body, indexed.pii_spans, roles)

        return RenderedDocument(
            id=document.id,
            title=document.title,
            created_at=document.created_at,
            text=text,
            redactions=redactions,
            untrusted=bool(indexed.flagged_rules),
        )

    def _checked_answer(
        self, request_id: str, question: str, rendered: Sequence[RenderedDocument]
    ) -> tuple[GuardedAnswer | None, Mode]:
        """The guarded answer and the mode that produced it; None means not found, no model call.

        An answer left with no valid citation is replaced by the extractive one (mode `fallback`).
        """
        if not rendered:
            return None, self.mode

        answer, mode = self._generate(request_id, question, rendered)
        if not answer.answered:
            return None, mode

        guarded = self._guard.check(answer, rendered)
        if guarded.cited_ids:
            return guarded, mode

        extract = self._guard.check(self._fallback.generate(question, rendered), rendered)
        return replace(extract, dropped_citations=guarded.dropped_citations), Mode.FALLBACK

    def _generate(
        self, request_id: str, question: str, rendered: Sequence[RenderedDocument]
    ) -> tuple[ModelAnswer, Mode]:
        if self._model is None:
            return self._fallback.generate(question, rendered), Mode.EXTRACTIVE

        try:
            return self._model.generate(question, rendered), Mode.LLM
        except ModelUnavailable as error:
            logger.warning("Request %s: model unavailable (%s)", request_id, error.reason)
            return self._fallback.generate(question, rendered), Mode.FALLBACK

    def _result(
        self,
        request_id: str,
        guarded: GuardedAnswer | None,
        mode: Mode,
        rendered: Sequence[RenderedDocument],
    ) -> AnswerResult:
        """Not found always carries the configured mode, so it reads the same in every case.

        An answer with no valid citation is not found too: nothing uncited is ever shown.
        """
        if guarded is None or not guarded.cited_ids:
            return AnswerResult(request_id, Outcome.NOT_FOUND, NOT_FOUND_TEXT, (), self.mode)

        titles = {document.id: document.title for document in rendered}
        citations = tuple(Citation(doc_id, titles[doc_id]) for doc_id in guarded.cited_ids)
        text = "\n\n".join(part for part in (PREFIXES[mode], guarded.text, FOOTER) if part)

        return AnswerResult(request_id, Outcome.ANSWERED, text, citations, mode)

    def _event(
        self,
        user: User,
        question: str,
        result: AnswerResult,
        guarded: GuardedAnswer | None,
        rendered: Sequence[RenderedDocument],
        started: float,
    ) -> AuditEvent:
        """Ids, counts and hashes only.

        The question went to the caller's own answer as typed, but the log is read by other
        people, so personal values in it are scrubbed here.
        """
        return AuditEvent(
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
            request_id=result.request_id,
            user_id=user.id,
            roles=tuple(sorted(role.value for role in user.roles)),
            question=self._redactor.scrub_text(question),
            outcome=result.outcome.value,
            mode=result.mode.value,
            model=self.model_name,
            retrieved=tuple(document.id for document in rendered),
            cited=tuple(citation.id for citation in result.citations),
            redactions=_redaction_counts(rendered),
            untrusted_docs=tuple(document.id for document in rendered if document.untrusted),
            dropped_citations=guarded.dropped_citations if guarded else 0,
            hidden_output_values=guarded.hidden_values if guarded else 0,
            answer_sha256=hashlib.sha256(result.answer.encode()).hexdigest(),
            latency_ms=round((time.monotonic() - started) * 1000),
        )


def _value_key(value: str, kind: PiiKind) -> tuple[str, str]:
    """Phones by digits, emails by lower case, anything else by its words (no punctuation)."""
    family = FAMILIES.get(kind, kind.value)
    if family == "phone":
        return family, phone_digits(value)
    if family == "email":
        return family, value.strip().lower()

    return family, " ".join(re.findall(r"\w+", value.casefold()))


def _was_shown(key: tuple[str, str], shown: set[tuple[str, str]]) -> bool:
    """Addresses match when either contains the other: a model may give only the street line."""
    family, value = key
    if family != "address":
        return key in shown

    return any(
        other_family == family and (f" {value} " in f" {other} " or f" {other} " in f" {value} ")
        for other_family, other in shown
    )


def _redaction_counts(rendered: Sequence[RenderedDocument]) -> dict[str, int]:
    """Hidden values by kind label, summed over the documents the caller was shown."""
    counts: Counter[PiiKind] = Counter()
    for document in rendered:
        counts.update(document.redactions)

    return {kind.value: count for kind, count in counts.items()}
