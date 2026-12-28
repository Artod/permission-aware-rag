"""Settings from the environment: empty means the default, a malformed number fails at start."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings, environment


@pytest.mark.parametrize(
    "env",
    [{}, {"TOP_K": "", "LLM_PROVIDER": "", "LLM_MODEL": "", "RELEVANCE_FLOOR": ""}],
    ids=["unset", "empty"],
)
def test_unset_or_empty_values_give_the_defaults(env: dict[str, str]) -> None:
    assert Settings.from_env(env) == Settings()


def test_set_values_are_read() -> None:
    settings = Settings.from_env({"TOP_K": "3", "LLM_MODEL": "claude-haiku-5-5"})

    assert (settings.top_k, settings.llm_model) == (3, "claude-haiku-5-5")


def test_the_provider_name_is_trimmed_and_lower_cased() -> None:
    assert Settings.from_env({"LLM_PROVIDER": " Anthropic "}).llm_provider == "anthropic"


@pytest.mark.parametrize("value", ["x", "0", "-2"], ids=["not-a-number", "zero", "negative"])
def test_a_bad_top_k_fails_at_startup(value: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"TOP_K": value})


def test_the_env_file_is_read_at_start_and_a_real_variable_wins(tmp_path: Path) -> None:
    file = tmp_path / ".env"
    file.write_text("ANTHROPIC_API_KEY=from-file\nLLM_MODEL=claude-haiku-5-5\n")

    env = environment({"ENV_FILE": str(file), "LLM_MODEL": "claude-opus-5-5"})

    assert (env["ANTHROPIC_API_KEY"], env["LLM_MODEL"]) == ("from-file", "claude-opus-5-5")


def test_a_missing_env_file_changes_nothing(tmp_path: Path) -> None:
    assert environment({"ENV_FILE": str(tmp_path / ".env")}) == {"ENV_FILE": str(tmp_path / ".env")}
