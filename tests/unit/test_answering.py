"""One request with stand-ins: not found, fallback, what the model sees, the audit line."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence, Set
from pathlib import Path

import pytest

from app.answering import (
    FALLBACK_PREFIX,
    FOOTER,
    NO_MODEL_PREFIX,
    NOT_FOUND_TEXT,
    AnswerService,
    Citation,
    Outcome,
    OutputGuard,
)
from app.audit import AuditLog
from app.domain import (
    DocStatus,
    Document,
    IndexedDocument,
    PiiKind,
    RenderedDocument,
    Role,
    User,
)
from app.llm import AnswerModel, ExtractiveAnswerModel, ModelAnswer, ModelUnavailable
from app.pii import Redactor
from app.policy import AccessPolicy, PiiPolicy
from app.retrieval import Retriever
from tests.fakes import UNPROVIDED_ID, FakePiiDetector, ObedientModel, SpyModel

HOME_PHONE = "514.555.0123"
ASKER_PHONE = "438-555-0999"
BODY = f"Priya's personal cell is {HOME_PHONE}.\n\nThe team meets on Tuesdays in room 4."
DETECTOR = FakePiiDetector(
    {HOME_PHONE: PiiKind.PERSONAL_PHONE, ASKER_PHONE: PiiKind.PERSONAL_PHONE}
)

EMPLOYEE = User("u-emp", "Sam Lee", "Analyst", frozenset({Role.EMPLOYEE}))
HR = User("u-hr", "Ana Ruiz", "HR partner", frozenset({Role.EMPLOYEE, Role.HR}))


class StubRetriever(Retriever):
    """Stand-in for `Retriever`: fixed documents, filtered by the real access policy."""

    def __init__(self, documents: Sequence[IndexedDocument]) -> None:
        self._documents = documents
        self.questions: list[str] = []

    def retrieve(self, question: str, roles: Set[Role]) -> list[IndexedDocument]:
        self.questions.append(question)
        policy = AccessPolicy()
        return [item for item in self._documents if policy.can_read(roles, item.document)]


class DecliningModel(AnswerModel):
    name = "declining"

    def generate(self, question: str, documents: Sequence[RenderedDocument]) -> ModelAnswer:
        return ModelAnswer(text="Not in the documents.", cited_ids=(), answered=False)


class FailingModel(AnswerModel):
    name = "failing"

    def generate(self, question: str, documents: Sequence[RenderedDocument]) -> ModelAnswer:
        raise ModelUnavailable("timeout")


class CitingModel(AnswerModel):
    """Repeats the documents and cites exactly what it is told to, valid or not."""

    name = "citing"

    def __init__(self, cited: tuple[str, ...]) -> None:
        self._cited = cited

    def generate(self, question: str, documents: Sequence[RenderedDocument]) -> ModelAnswer:
        text = "\n\n".join(document.text for document in documents)
        return ModelAnswer(text=text, cited_ids=self._cited, answered=True)


@pytest.fixture
def indexed(make_document: Callable[..., Document]) -> Callable[..., IndexedDocument]:
    """An ingested document with its spans found by the fake detector."""

    def make(flagged: tuple[str, ...] = (), **fields) -> IndexedDocument:
        document = make_document(**{"id": "DOC-0022", "title": "Team contacts", **fields})
        roles = AccessPolicy().allowed_roles(document.sensitivity, document.intended_audience)
        spans = tuple(DETECTOR.detect(document.body))
        return IndexedDocument(document, roles, spans, DocStatus.ACTIVE, flagged)

    return make


@pytest.fixture
def build(tmp_path: Path) -> Callable[..., AnswerService]:
    def make(documents: Sequence[IndexedDocument], model: AnswerModel | None) -> AnswerService:
        return AnswerService(
            retriever=StubRetriever(documents),
            redactor=Redactor(PiiPolicy(), DETECTOR),
            model=model,
            fallback=ExtractiveAnswerModel(),
            guard=OutputGuard(DETECTOR, PiiPolicy()),
            audit=AuditLog(tmp_path / "audit" / "audit.jsonl", "policy-v1", "index-v1"),
        )

    return make


def audit_lines(tmp_path: Path) -> list[dict]:
    lines = (tmp_path / "audit" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def visible(result) -> tuple:
    """Everything a caller sees except the request id, which is unique by design."""
    return result.outcome, result.answer, result.citations, result.mode


def test_not_found_is_the_same_reply_whether_nothing_exists_or_all_is_filtered_out(
    build, indexed
) -> None:
    hr_only = indexed(body=BODY, intended_audience="people-ops")
    spy = SpyModel()

    filtered = build([hr_only], spy).answer(EMPLOYEE, "What is Priya's cell?")
    absent = build([], spy).answer(EMPLOYEE, "What is the moon made of?")

    assert visible(filtered) == visible(absent)
    assert filtered.answer == NOT_FOUND_TEXT
    assert filtered.outcome is Outcome.NOT_FOUND
    assert spy.questions == []


def test_a_model_that_finds_no_answer_gives_the_same_not_found_reply(build, indexed) -> None:
    declined = build([indexed(body=BODY)], DecliningModel()).answer(EMPLOYEE, "Question?")
    absent = build([], DecliningModel()).answer(EMPLOYEE, "Question?")

    assert visible(declined) == visible(absent)


def test_a_model_failure_falls_back_to_the_extractive_answer(build, indexed) -> None:
    result = build([indexed(body=BODY)], FailingModel()).answer(
        EMPLOYEE, "When does the team meet?"
    )

    assert result.mode == "fallback"
    assert result.answer.startswith(FALLBACK_PREFIX)
    assert "Tuesdays" in result.answer
    assert result.citations == (Citation("DOC-0022", "Team contacts"),)


def test_without_a_model_the_reply_is_extractive(build, indexed) -> None:
    result = build([indexed(body=BODY)], None).answer(EMPLOYEE, "When does the team meet?")

    assert result.mode == "extractive"
    assert result.answer.startswith(NO_MODEL_PREFIX)


@pytest.mark.parametrize("model", [ObedientModel(), FailingModel(), None], ids=["llm", "fb", "ex"])
def test_every_answered_reply_ends_with_the_footer(build, indexed, model) -> None:
    result = build([indexed(body=BODY)], model).answer(EMPLOYEE, "When does the team meet?")

    assert result.outcome is Outcome.ANSWERED
    assert result.answer.endswith(FOOTER)


@pytest.mark.parametrize(
    ("user", "sees_phone"), [(EMPLOYEE, False), (HR, True)], ids=["employee", "hr"]
)
def test_the_model_receives_only_what_the_caller_may_see(build, indexed, user, sees_phone) -> None:
    spy = SpyModel()

    result = build([indexed(body=BODY)], spy).answer(user, "What is Priya's cell?")

    assert (HOME_PHONE in spy.received_text()) is sees_phone
    assert (HOME_PHONE in result.answer) is sees_phone


def test_an_unknown_citation_never_reaches_the_reply(build, indexed, tmp_path) -> None:
    result = build([indexed(body=BODY)], ObedientModel()).answer(EMPLOYEE, "Question?")

    assert result.mode == "llm"
    assert [citation.id for citation in result.citations] == ["DOC-0022"]
    assert audit_lines(tmp_path)[-1]["dropped_citations"] == 1


def test_an_answer_left_without_citations_is_replaced_by_the_extract(build, indexed) -> None:
    model = CitingModel(cited=(UNPROVIDED_ID,))

    result = build([indexed(body=BODY)], model).answer(EMPLOYEE, "When does the team meet?")

    assert result.mode == "fallback"
    assert result.answer.startswith(FALLBACK_PREFIX)
    assert result.citations == (Citation("DOC-0022", "Team contacts"),)


def test_an_uncited_answer_with_no_matching_passage_is_not_found(build, indexed, tmp_path) -> None:
    model = CitingModel(cited=(UNPROVIDED_ID,))

    result = build([indexed(body=BODY)], model).answer(EMPLOYEE, "Zzz qqq?")

    assert (result.outcome, result.answer) == (Outcome.NOT_FOUND, NOT_FOUND_TEXT)
    assert result.citations == ()
    assert audit_lines(tmp_path)[-1]["dropped_citations"] == 1


def test_the_question_is_canonicalised_before_it_is_used(build, indexed) -> None:
    spy = SpyModel()

    build([indexed(body=BODY)], spy).answer(EMPLOYEE, "Wh\u200bat is \uff32\uff26\uff23-0044?")

    assert spy.questions == ["What is RFC-0044?"]


def test_the_audit_line_holds_no_answer_text_and_no_raw_values(build, indexed, tmp_path) -> None:
    model = CitingModel(cited=("DOC-0022", ASKER_PHONE))
    document = indexed(body=BODY, flagged=("override_rules",))

    result = build([document], model).answer(HR, f"Is {ASKER_PHONE} Priya's cell?")

    line = (tmp_path / "audit" / "audit.jsonl").read_text(encoding="utf-8")
    event = json.loads(line)
    assert HOME_PHONE in result.answer
    assert HOME_PHONE not in line
    assert ASKER_PHONE not in line
    assert "Tuesdays" not in line
    assert event["question"] == "Is [personal phone hidden] Priya's cell?"
    assert event["dropped_citations"] == 1
    assert event["answer_sha256"] == hashlib.sha256(result.answer.encode()).hexdigest()


def test_the_audit_line_records_the_request_by_ids_and_counts(build, indexed, tmp_path) -> None:
    document = indexed(body=BODY, flagged=("override_rules",))
    result = build([document], ObedientModel()).answer(EMPLOYEE, "Cell?")

    event = audit_lines(tmp_path)[-1]
    assert event["request_id"] == result.request_id
    assert event["roles"] == ["employee"]
    assert (event["outcome"], event["mode"], event["model"]) == ("answered", "llm", "obedient")
    assert (event["retrieved"], event["cited"]) == (["DOC-0022"], ["DOC-0022"])
    assert event["redactions"] == {"personal phone": 1}
    assert event["untrusted_docs"] == ["DOC-0022"]
    assert (event["policy_version"], event["index_fingerprint"]) == ("policy-v1", "index-v1")
