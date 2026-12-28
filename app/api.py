"""The HTTP surface: ask a question, list users for the picker, health, and the page.

Decision: the caller is only the `X-User-Id` header, resolved on the server; it stands in for a
verified token from an identity provider (authentication is out of scope). Errors carry a fixed
code and message and never a stack trace or an internal name. No route returns a document by id.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from app.config import Settings, environment
from app.container import Services, build_services
from app.domain import User
from app.identity import UnknownUser

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'",
    "X-Content-Type-Options": "nosniff",
}

ERRORS: dict[int, tuple[str, str]] = {
    400: ("invalid_request", "Send JSON with a question of 1 to 1,000 characters."),
    401: ("unknown_user", "Choose a known user."),
    404: ("not_found", "There is nothing at this address."),
    405: ("method_not_allowed", "This address does not accept that method."),
    422: ("invalid_request", "Send JSON with a question of 1 to 1,000 characters."),
    500: ("internal_error", "Something went wrong. Please try again."),
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_app(services: Services | None = None) -> FastAPI:
    """Uvicorn calls this with no arguments and the services are built from the environment."""
    if services is None:
        logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
        logging.getLogger("app").setLevel(logging.INFO)
        services = build_services(Settings.from_env(environment(os.environ)))

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.middleware("http")(_headers_and_failures)
    app.add_exception_handler(UnknownUser, lambda request, error: _error(401))
    app.add_exception_handler(RequestValidationError, lambda request, error: _error(422))
    app.add_exception_handler(HTTPException, _http_error)

    app.state.services = services  # read by `_caller`, a module function FastAPI can resolve

    @app.post("/api/ask")
    def ask(request: AskRequest, user: Annotated[User, Depends(_caller)]) -> dict[str, Any]:
        """`request_id`, `outcome`, `answer`, `citations` (id and title) and `mode`."""
        return asdict(services.answer_service.answer(user, request.question))

    @app.get("/api/users")
    def users() -> list[dict[str, Any]]:
        return [
            {"id": user.id, "name": user.name, "title": user.title, "roles": sorted(user.roles)}
            for user in services.users.all()
        ]

    @app.get("/health")
    def health() -> dict[str, Any]:
        report = services.report
        return {
            "status": "ok",
            "mode": services.answer_service.mode,
            "model": services.answer_service.model_name,
            "documents": {
                "active": report.active,
                "superseded": report.superseded,
                "quarantined": report.quarantined,
                "skipped": report.skipped,
            },
            "policy_version": services.policy_version,
            "index_fingerprint": services.index_fingerprint,
        }

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR))
    return app


def _caller(request: Request, x_user_id: Annotated[str, Header()] = "") -> User:
    """The user behind the header, the only identity a request carries; unknown means 401."""
    return request.app.state.services.users.get(x_user_id)


async def _headers_and_failures(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Security headers on every response; an unexpected failure becomes a fixed 500.

    Only the error type is logged: an exception message could carry a question or a value.
    """
    try:
        response = await call_next(request)
    except Exception as error:
        request_id = uuid.uuid4().hex
        logger.error("Request %s failed with %s", request_id, type(error).__name__)
        response = _error(500, request_id)

    response.headers.update(SECURITY_HEADERS)
    return response


async def _http_error(request: Request, error: Exception) -> JSONResponse:
    """Framework errors (unknown path, wrong method) in the same shape as every other error.

    Starlette types every handler's error as `Exception`; this one receives `HTTPException`.
    """
    status = error.status_code if isinstance(error, HTTPException) else 500
    return _error(status if status in ERRORS else 500)


def _error(status: int, request_id: str | None = None) -> JSONResponse:
    """The fixed body for a status; a 500 carries the request id that its log line names."""
    code, message = ERRORS[status]
    body = {
        "error": {"code": code, "message": message, "request_id": request_id or uuid.uuid4().hex}
    }
    return JSONResponse(body, status_code=status)
