"""Base models. Everything is immutable and rejects unknown fields."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints


class StrictModel(BaseModel):
    """Internal and API contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMModel(BaseModel):
    """Contracts filled in by an LLM: no type coercion, so ``"0.9"`` is not a float.

    Parse with ``model_validate_json``. Strict mode still accepts JSON arrays for tuples and JSON strings for
    enums there, but not in ``model_validate``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


def _text(max_length: int) -> StringConstraints:
    return StringConstraints(strip_whitespace=True, min_length=1, max_length=max_length)


ShortText = Annotated[str, _text(500)]
MediumText = Annotated[str, _text(4_000)]
LongText = Annotated[str, _text(20_000)]
ToolName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
