"""Long-term memory contracts."""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from maw.schemas.base import LLMModel, ShortText, StrictModel
from maw.schemas.enums import MemoryKind

MAX_NEW_MEMORIES = 5


class NewMemory(LLMModel):
    kind: MemoryKind
    text: ShortText = Field(
        description="One self-contained statement that is useful without this run's context."
    )
    confidence: float = Field(ge=0, le=1, description="How well the results support it.")


class MemoryExtraction(LLMModel):
    memories: tuple[NewMemory, ...] = Field(
        max_length=MAX_NEW_MEMORIES, description="Empty if nothing is worth remembering."
    )


class MemoryHit(StrictModel):
    id: UUID
    kind: MemoryKind
    text: str
