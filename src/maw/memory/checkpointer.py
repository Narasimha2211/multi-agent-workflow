"""Checkpoint serialization."""

from __future__ import annotations

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer


def create_serializer() -> JsonPlusSerializer:
    """Refuses to load application types. Graph state is plain JSON, so none should ever be stored."""
    return JsonPlusSerializer(allowed_msgpack_modules=None)
