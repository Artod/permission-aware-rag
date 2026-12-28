"""The provider setting decides which answer model is built."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.container import _language_model
from app.llm import AnthropicAnswerModel


def test_anthropic_is_the_default_provider_and_needs_a_key() -> None:
    assert isinstance(_language_model(Settings(anthropic_api_key="test-key")), AnthropicAnswerModel)
    assert _language_model(Settings()) is None


def test_an_unknown_provider_runs_without_a_model(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings.from_env({"LLM_PROVIDER": "openai", "ANTHROPIC_API_KEY": "test-key"})

    assert _language_model(settings) is None
    assert "Unknown LLM_PROVIDER 'openai'" in caplog.text
    assert [record.levelname for record in caplog.records] == ["WARNING"]
