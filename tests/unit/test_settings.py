from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from maw.settings import Provider, Settings, parse_model_ref

ENV_EXAMPLE = Path(__file__).parents[2] / ".env.example"


def test_defaults_need_no_environment() -> None:
    settings = Settings()
    assert settings.openai_api_key is None
    assert settings.embedding_provider == "local"
    assert settings.approval_ttl == timedelta(hours=72)


def test_reads_prefixed_nested_and_provider_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAW_LIMITS__MAX_STEPS", "7")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-gw-secret")
    settings = Settings()
    assert settings.limits.max_steps == 7
    assert settings.limits.max_tokens == 100_000
    assert settings.openai_base_url == "http://localhost:8000/v1"
    assert "sk-gw-secret" not in repr(settings)


def test_env_example_matches_the_defaults() -> None:
    assert Settings(_env_file=ENV_EXAMPLE) == Settings()


def test_env_example_has_no_unknown_variables() -> None:
    known = {(f.validation_alias or f"MAW_{name.upper()}") for name, f in Settings.model_fields.items()}
    lines = [line.removeprefix("# ") for line in ENV_EXAMPLE.read_text().splitlines()]
    names = {line.split("=")[0] for line in lines if "=" in line and line.split("=")[0].isupper()}
    assert "OPENAI_BASE_URL" in names
    assert {name.split("__")[0] for name in names} <= known


@pytest.mark.parametrize(
    "overrides",
    [
        {"MAW_DATABASE_URL": "postgresql+asyncpg://localhost/maw"},
        {"MAW_PLANNER_MODEL": "gpt-4o"},
        {"MAW_PLANNER_MODEL": "mistral:large"},
        {"MAW_LEASE_TTL_S": "20", "MAW_LEASE_HEARTBEAT_S": "10"},
        {"MAW_EMBEDDING_PROVIDER": "openai"},
        {"MAW_CONFIDENCE_THRESHOLD": "1.5"},
        {"MAW_LIMITS__MAX_STEPS": "0"},
        {"MAW_LIMITS__TYPO": "1"},
    ],
)
def test_rejects_bad_configuration(monkeypatch: pytest.MonkeyPatch, overrides: dict[str, str]) -> None:
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_model_ref_keeps_colons_in_the_model_name() -> None:
    assert parse_model_ref("openai:llama3.1:8b") == (Provider.OPENAI, "llama3.1:8b")
