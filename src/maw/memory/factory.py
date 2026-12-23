"""Builds the memory store from settings."""

from __future__ import annotations

import openai
from sqlalchemy import Engine

from maw.memory.chroma import ChromaMemory
from maw.memory.embeddings import Embeddings, LocalEmbeddings, OpenAIEmbeddings
from maw.settings import Settings


def create_memory(settings: Settings, engine: Engine) -> ChromaMemory:
    """Opens no connections and loads no model yet."""
    return ChromaMemory(
        engine,
        create_embeddings(settings),
        url=settings.chroma_url,
        timeout_s=settings.chroma_timeout_s,
        top_k=settings.memory_top_k,
        min_similarity=settings.memory_min_similarity,
    )


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "local":
        return LocalEmbeddings()
    assert settings.openai_embedding_api_key is not None  # noqa: S101 - checked by Settings
    return OpenAIEmbeddings(
        openai.OpenAI(
            api_key=settings.openai_embedding_api_key.get_secret_value(),
            base_url="https://api.openai.com/v1",  # not OPENAI_BASE_URL: llm-gateway has no embeddings route
            timeout=10,
            max_retries=1,
        )
    )
