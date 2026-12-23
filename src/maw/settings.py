"""Configuration from environment variables (prefix ``MAW_``) and an optional ``.env`` file.

Provider credentials use their conventional unprefixed names, e.g. ``OPENAI_API_KEY``.
"""

from __future__ import annotations

from datetime import timedelta
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from maw.schemas.limits import RunLimits


class Provider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MAW_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    env: Literal["dev", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8100, ge=1, le=65_535)
    api_url: str = "http://localhost:8100"  # where the UI finds the API

    # --- infrastructure ---
    database_url: str = "postgresql+psycopg://maw:maw@localhost:5433/maw"
    db_pool_size: int = Field(default=10, ge=1)
    redis_url: str = "redis://localhost:6380/0"
    chroma_url: str = "http://localhost:8200"

    # --- model providers ---
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    # "provider:model" for each role
    planner_model: str = "anthropic:claude-sonnet-5-6"
    worker_model: str = "anthropic:claude-sonnet-5-6"
    reviewer_model: str = "anthropic:claude-sonnet-5-6"
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)  # llm-gateway already retries, so 1 is used behind it
    # Includes thinking tokens. The Anthropic SDK requires streaming above about 21,000.
    llm_max_output_tokens: int = Field(default=16_000, ge=1_024, le=20_000)

    # --- memory ---
    embedding_provider: Literal["local", "openai"] = "local"
    openai_embedding_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENAI_EMBEDDING_API_KEY"
    )

    # A run waits at most this long for each Chroma request, then goes on without memories.
    chroma_timeout_s: float = Field(default=5.0, gt=0)
    memory_top_k: int = Field(default=5, ge=1, le=20)
    # Cosine similarity. With MiniLM, unrelated text stayed below 0.13 and related text started at 0.2.
    memory_min_similarity: float = Field(default=0.2, ge=0, le=1)

    # --- tools ---
    tavily_api_key: SecretStr | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    workspace_files_dir: Path = Path(".data/files")

    # --- guardrails and approval ---
    limits: RunLimits = RunLimits()
    confidence_threshold: float = Field(default=0.75, ge=0, le=1)
    approval_ttl_hours: int = Field(default=72, ge=1)

    # --- run lease ---
    lease_ttl_s: int = Field(default=60, ge=5)
    lease_heartbeat_s: int = Field(default=15, ge=1)
    max_failed_attempts: int = Field(default=5, ge=1)

    @field_validator("database_url")
    @classmethod
    def _require_psycopg(cls, value: str) -> str:
        if not value.startswith("postgresql+psycopg://"):
            raise ValueError("must start with postgresql+psycopg:// (one driver serves sync and async code)")
        return value

    @field_validator("planner_model", "worker_model", "reviewer_model")
    @classmethod
    def _check_model_ref(cls, value: str) -> str:
        parse_model_ref(value)
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.lease_ttl_s < 3 * self.lease_heartbeat_s:
            raise ValueError(
                "lease_ttl_s must be at least 3x lease_heartbeat_s, to survive missed heartbeats"
            )
        if self.embedding_provider == "openai" and self.openai_embedding_api_key is None:
            raise ValueError("OPENAI_EMBEDDING_API_KEY is required when embedding_provider is openai")
        return self

    @property
    def approval_ttl(self) -> timedelta:
        return timedelta(hours=self.approval_ttl_hours)


def parse_model_ref(ref: str) -> tuple[Provider, str]:
    """Split ``provider:model``. The model may itself contain colons, e.g. ``openai:llama3.1:8b``."""
    provider, _, model = ref.partition(":")
    if provider not in {p.value for p in Provider} or not model:
        raise ValueError(f"model must look like 'openai:<model>' or 'anthropic:<model>', got {ref!r}")
    return Provider(provider), model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
