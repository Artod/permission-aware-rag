"""Roles come from the directory only: one role or a list, plus employee, unknown names ignored."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.domain import Role
from app.identity import UnknownUser, UserDirectory


def directory_from(tmp_path: Path, records: object) -> UserDirectory:
    path = tmp_path / "users.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return UserDirectory.from_file(path)


@pytest.mark.parametrize(
    ("user_id", "roles"),
    [
        pytest.param("u_alice", {Role.EMPLOYEE}, id="alice is an employee only"),
        pytest.param("u_priya", {Role.EMPLOYEE, Role.HR}, id="priya is hr"),
        pytest.param("u_marcus", {Role.EMPLOYEE, Role.ENGINEERING}, id="marcus is engineering"),
        pytest.param("u_dana", {Role.EMPLOYEE, Role.SECURITY}, id="dana is security"),
    ],
)
def test_real_users_get_their_role_plus_employee(
    users: UserDirectory, user_id: str, roles: set[Role]
) -> None:
    assert users.get(user_id).roles == roles


def test_all_lists_every_real_user_in_file_order(users: UserDirectory) -> None:
    assert [user.id for user in users.all()] == ["u_alice", "u_priya", "u_marcus", "u_dana"]


@pytest.mark.parametrize(
    ("record", "roles"),
    [
        pytest.param({"role": "hr", "roles": ["security"]}, {"hr", "security"}, id="role and list"),
        pytest.param({"roles": ["hr", "engineering"]}, {"hr", "engineering"}, id="list only"),
        pytest.param({"role": "admin"}, set(), id="unknown role ignored"),
        pytest.param({"role": "HR"}, set(), id="role names are exact"),
        pytest.param({"roles": "security"}, set(), id="roles must be a list"),
        pytest.param({"roles": [{"name": "hr"}, 7]}, set(), id="non-string roles ignored"),
        pytest.param({}, set(), id="no role at all"),
    ],
)
def test_effective_roles_fail_closed(tmp_path: Path, record: dict, roles: set[str]) -> None:
    directory = directory_from(tmp_path, [{"id": "u_test", "name": "Test", **record}])

    assert directory.get("u_test").roles == {Role(name) for name in roles} | {Role.EMPLOYEE}


def test_malformed_and_duplicate_records_are_skipped(tmp_path: Path) -> None:
    directory = directory_from(
        tmp_path,
        [
            {"id": "u_one", "name": "First", "role": "employee"},
            {"id": "u_one", "name": "Second", "role": "security"},
            {"name": "No id", "role": "hr"},
            "not a record",
        ],
    )

    assert [user.name for user in directory.all()] == ["First"]
    assert directory.get("u_one").roles == {Role.EMPLOYEE}


@pytest.mark.parametrize("user_id", ["u_nobody", "", "U_ALICE"])
def test_unknown_user_is_refused(users: UserDirectory, user_id: str) -> None:
    with pytest.raises(UnknownUser):
        users.get(user_id)
