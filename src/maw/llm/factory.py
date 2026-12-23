"""Builds the client for each agent role from settings."""

from __future__ import annotations

from typing import Literal

import anthropic
import openai

from maw.llm.anthropic_client import AnthropicClient
from maw.llm.base import LLMClient
from maw.llm.metering import ModelHandle
from maw.llm.openai_client import OpenAIClient
from maw.settings import Provider, Settings, parse_model_ref

Role = Literal["planner", "worker", "reviewer"]


class ConfigurationError(Exception):
    """A setting needed for this operation is missing."""


def create_model(settings: Settings, role: Role) -> ModelHandle:
    refs = {
        "planner": settings.planner_model,
        "worker": settings.worker_model,
        "reviewer": settings.reviewer_model,
    }
    provider, model = parse_model_ref(refs[role])
    client = _openai(settings) if provider is Provider.OPENAI else _anthropic(settings)
    return ModelHandle(client=client, name=model, max_output_tokens=settings.llm_max_output_tokens)


def _openai(settings: Settings) -> LLMClient:
    if settings.openai_api_key is None:
        raise ConfigurationError("OPENAI_API_KEY is required for openai: models")
    behind_gateway = settings.openai_base_url is not None
    return OpenAIClient(
        openai.OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            # Explicit, so the SDK does not read OPENAI_BASE_URL on its own.
            base_url=settings.openai_base_url or "https://api.openai.com/v1",
            timeout=settings.llm_timeout_s,
            max_retries=min(settings.llm_max_retries, 1) if behind_gateway else settings.llm_max_retries,
        )
    )


def _anthropic(settings: Settings) -> LLMClient:
    if settings.anthropic_api_key is None:
        raise ConfigurationError("ANTHROPIC_API_KEY is required for anthropic: models")
    return AnthropicClient(
        anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    )
