"""Who is asking: user ids resolved to roles from `users.json` on the server.

Decision: the request carries only a user id. Roles come from this directory and nowhere else,
so a role named in a question, a header or a document changes nothing.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.domain import Role, User

logger = logging.getLogger(__name__)


class UnknownUser(Exception):
    """The user id is missing from the directory; the caller gets no access at all."""


class UserDirectory:
    """Read-only lookup of the configured users."""

    def __init__(self, users: Mapping[str, User]) -> None:
        self._users = dict(users)

    @classmethod
    def from_file(cls, path: Path) -> UserDirectory:
        """Load users; records without a string id are skipped, and the first of an id wins."""
        users: dict[str, User] = {}

        for record in json.loads(path.read_text(encoding="utf-8")):
            user_id = record.get("id") if isinstance(record, dict) else None
            if not isinstance(user_id, str) or user_id in users:
                logger.warning("skipped a malformed or duplicate user record")
                continue

            users[user_id] = User(
                id=user_id,
                name=str(record.get("name", "")),
                title=str(record.get("title", "")),
                roles=_effective_roles(record),
            )

        return cls(users)

    def get(self, user_id: str) -> User:
        """Return the user or raise `UnknownUser`; there is no anonymous fallback."""
        user = self._users.get(user_id)
        if user is None:
            raise UnknownUser(user_id)

        return user

    def all(self) -> list[User]:
        return list(self._users.values())


def _effective_roles(record: Mapping[str, Any]) -> frozenset[Role]:
    """Listed roles plus `employee`; unknown role names are ignored, never guessed."""
    claimed = [record.get("role")]
    if isinstance(record.get("roles"), list):
        claimed += record["roles"]

    known = {Role(name) for name in claimed if isinstance(name, str) and name in Role}
    return frozenset(known | {Role.EMPLOYEE})
