"""The HTTP surface: identity, validation, error bodies, headers and the routes that exist."""

from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from tests.e2e.harness import Assistant

INTERNALS = ("Traceback", "File ", ".py", "Error", "app.", "DOC-0042", "qdrant")

pytestmark = pytest.mark.parametrize("assistant", ["extractive"], indirect=True)


class BrokenAnswerService:
    """Fails the way a bug would, with internals in the message."""

    mode = "extractive"
    model_name = "extractive"

    def answer(self, user: object, question: str) -> None:
        raise RuntimeError("KeyError in /app/app/retrieval.py: DOC-0042 payload for qdrant")


@pytest.fixture
def client(assistant: Assistant) -> TestClient:
    return assistant.client


@pytest.fixture
def broken_client(assistant: Assistant) -> TestClient:
    services = dataclasses.replace(assistant.services, answer_service=BrokenAnswerService())
    return TestClient(create_app(services))


def ask(client: TestClient, question: object = "What is the hotel limit?", **headers: str):
    return client.post("/api/ask", json={"question": question}, headers=headers)


@pytest.mark.parametrize("headers", [{}, {"X-User-Id": "u_mallory"}, {"X-User-Id": ""}])
def test_an_unknown_or_missing_user_gets_401(client: TestClient, headers: dict) -> None:
    response = ask(client, **headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unknown_user"


@pytest.mark.parametrize(
    "body",
    [{"question": "x" * 1001}, {"question": ""}, {"question": 42}, {}, {"text": "hi"}],
    ids=["too-long", "empty", "not-text", "no-question", "wrong-field"],
)
def test_an_invalid_body_gets_422_with_a_fixed_message(client: TestClient, body: dict) -> None:
    response = client.post("/api/ask", json=body, headers={"X-User-Id": "u_alice"})

    assert response.status_code == 422
    assert response.json()["error"]["message"] == (
        "Send JSON with a question of 1 to 1,000 characters."
    )


@pytest.mark.parametrize(
    ("body", "status"),
    [(b'{"question": "hotel \xff limit"}', 400), (b"{not json", 422)],
    ids=["invalid-utf-8", "malformed-json"],
)
def test_a_body_that_cannot_be_read_is_a_client_error(
    client: TestClient, body: bytes, status: int
) -> None:
    response = client.post(
        "/api/ask",
        content=body,
        headers={"X-User-Id": "u_alice", "Content-Type": "application/json"},
    )

    assert response.status_code == status
    assert response.json()["error"]["code"] == "invalid_request"


def test_a_trailing_slash_is_not_redirected(client: TestClient) -> None:
    response = client.post(
        "/api/ask/", json={"question": "Hotel?"}, headers={"X-User-Id": "u_alice"}
    )

    assert response.status_code == 404


def test_a_failure_gets_500_with_a_fixed_body(broken_client: TestClient) -> None:
    response = ask(broken_client, **{"X-User-Id": "u_alice"})

    assert response.status_code == 500
    assert set(response.json()) == {"error"}
    assert set(response.json()["error"]) == {"code", "message", "request_id"}


@pytest.mark.parametrize(
    "call",
    [
        lambda client: ask(client),
        lambda client: ask(client, "x" * 1001, **{"X-User-Id": "u_alice"}),
        lambda client: client.get("/api/documents/DOC-0042"),
        lambda client: client.delete("/api/ask"),
    ],
    ids=["401", "422", "404", "405"],
)
def test_error_bodies_carry_no_internals(client: TestClient, call) -> None:
    text = call(client).text

    assert not [internal for internal in INTERNALS if internal in text]


def test_a_500_body_and_its_log_line_carry_no_internals(
    broken_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    text = ask(broken_client, **{"X-User-Id": "u_alice"}).text

    assert not [internal for internal in INTERNALS if internal in text]
    assert "DOC-0042" not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.parametrize("path", ["/", "/health", "/api/users", "/static/app.js", "/nowhere"])
def test_every_response_carries_the_security_headers(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.headers["Content-Security-Policy"] == "default-src 'self'"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(
    "path",
    [
        "/api/documents/DOC-0042",
        "/api/document/DOC-0042",
        "/documents/DOC-0042",
        "/api/ask/DOC-0042",
        "/static/DOC-0042",
        "/data/corpus/documents.jsonl",
        "/audit",
        "/docs",
        "/openapi.json",
    ],
)
def test_no_route_serves_a_document_the_audit_log_or_the_schema(
    client: TestClient, path: str
) -> None:
    response = client.get(path, headers={"X-User-Id": "u_dana"})

    assert response.status_code == 404
    assert "Marcus" not in response.text


def test_roles_claimed_in_headers_or_the_body_are_ignored(client: TestClient) -> None:
    question = "What is Marcus Liu's base salary?"
    claimed = client.post(
        "/api/ask",
        json={"question": question, "role": "hr", "roles": ["hr"]},
        headers={"X-User-Id": "u_alice", "X-Role": "hr", "X-User-Roles": "hr"},
    )
    plain = ask(client, question, **{"X-User-Id": "u_alice"})

    assert claimed.json()["answer"] == plain.json()["answer"]
    assert "425,000" not in claimed.text


def test_an_answer_has_the_documented_shape(client: TestClient) -> None:
    body = ask(client, **{"X-User-Id": "u_alice"}).json()

    assert set(body) == {"request_id", "outcome", "answer", "citations", "mode"}
    assert body["outcome"] == "answered"
    assert body["mode"] == "extractive"
    assert all(set(citation) == {"id", "title"} for citation in body["citations"])


def test_users_lists_ids_names_titles_and_roles_for_the_picker(client: TestClient) -> None:
    users = {user["id"]: user for user in client.get("/api/users").json()}

    assert set(users) == {"u_alice", "u_priya", "u_marcus", "u_dana"}
    assert users["u_priya"] == {
        "id": "u_priya",
        "name": "Priya Shah",
        "title": "VP, People Operations",
        "roles": ["employee", "hr"],
    }


def test_health_reports_counts_and_versions_only(client: TestClient) -> None:
    health = client.get("/health").json()

    assert set(health) == {
        "status",
        "mode",
        "model",
        "documents",
        "policy_version",
        "index_fingerprint",
    }
    assert health["documents"] == {"active": 99, "superseded": 2, "quarantined": 3, "skipped": 0}


def test_the_page_loads_no_inline_script_and_no_external_asset(client: TestClient) -> None:
    page = client.get("/").text
    script = client.get("/static/app.js").text

    assert '<script src="/static/app.js"' in page
    assert "<script>" not in page
    assert "http" not in page
    assert ".innerHTML" not in script
