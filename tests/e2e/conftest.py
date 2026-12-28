"""One service per mode, built once per session; building one takes a few seconds."""

from __future__ import annotations

import pytest

from app.domain import Role
from tests.e2e.harness import MODES, Assistant, build_assistant, prepare_data, readable_by


@pytest.fixture(scope="session", params=MODES)
def assistant(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Assistant:
    data_dir = prepare_data(tmp_path_factory.mktemp(f"full-{request.param}"))
    return build_assistant(data_dir, request.param)


@pytest.fixture(scope="session")
def employee_world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Assistant]:
    """Per mode, a service whose corpus holds only what an employee may read."""
    keep = readable_by(frozenset({Role.EMPLOYEE}))
    return {
        mode: build_assistant(prepare_data(tmp_path_factory.mktemp(f"employee-{mode}"), keep), mode)
        for mode in MODES
    }
