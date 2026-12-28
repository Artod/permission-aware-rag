"""Runtime settings, read once from the environment.

Decision: every value has a working default, so `docker compose up` needs no `.env` file.
An API key is optional: without one the service answers in extractive mode.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


def environment(env: Mapping[str, str]) -> dict[str, str]:
    """The given environment, completed from the file that `ENV_FILE` names, if it exists.

    Why: compose passes variables only when it creates a container, so a key added to `.env`
    later would not survive a plain restart. The service reads the mounted file at every start.
    """
    path = env.get("ENV_FILE")
    if not path or not Path(path).is_file():
        return dict(env)

    from_file = {key: value for key, value in dotenv_values(path).items() if value is not None}
    return {**from_file, **env}


@dataclass(frozen=True)
class Settings:
    """Plain values; nothing else reads the environment."""

    llm_provider: str = "anthropic"  # which `AnswerModel` the container builds
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-5-5"
    qdrant_url: str = "http://qdrant:6333"
    data_dir: Path = Path("data")
    audit_log: Path = Path("audit/audit.jsonl")
    top_k: int = 8
    # Calibrated on eval/retrieval_questions.yaml: a little under the weakest correct document
    # (0.549). It trims, but does not separate, off-topic questions; the model decides "not found".
    relevance_floor: float = 0.52
    # Must match the model baked into the image (Dockerfile ARG EMBEDDING_MODEL).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache: Path = Path(".cache/fastembed")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        """Build settings from environment variables; a malformed number fails at startup.

        An empty variable means the default, as when compose passes `${LLM_MODEL:-}`.
        """
        defaults = cls()

        settings = cls(
            llm_provider=(env.get("LLM_PROVIDER") or defaults.llm_provider).strip().lower(),
            anthropic_api_key=env.get("ANTHROPIC_API_KEY", "").strip(),
            llm_model=env.get("LLM_MODEL") or defaults.llm_model,
            qdrant_url=env.get("QDRANT_URL") or defaults.qdrant_url,
            data_dir=Path(env.get("DATA_DIR") or defaults.data_dir),
            audit_log=Path(env.get("AUDIT_LOG") or defaults.audit_log),
            top_k=int(env.get("TOP_K") or defaults.top_k),
            relevance_floor=float(env.get("RELEVANCE_FLOOR") or defaults.relevance_floor),
            embedding_model=env.get("EMBEDDING_MODEL") or defaults.embedding_model,
            embedding_cache=Path(env.get("FASTEMBED_CACHE_PATH") or defaults.embedding_cache),
        )
        if settings.top_k < 1:
            raise ValueError("TOP_K must be at least 1")

        return settings

    @property
    def corpus_dirs(self) -> tuple[Path, Path]:
        """The shipped corpus and the folder where a reviewer can drop extra documents."""
        return self.data_dir / "corpus", self.data_dir / "extra"

    @property
    def organisation_file(self) -> Path:
        """The organisation's own phones, streets and email domain (`OrganisationContacts`)."""
        return self.data_dir / "organisation.yaml"

    @property
    def users_file(self) -> Path:
        return self.data_dir / "corpus" / "users.json"
