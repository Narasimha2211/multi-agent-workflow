"""Semantic memory contract."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from maw.schemas.memory import MemoryHit, NewMemory


class MemoryStore(Protocol):
    """Failures may raise anything: the graph treats memory as optional and carries on without it."""

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        """Relevant memories of this workspace only, best first, already limited to a prompt-sized number."""
        ...

    def save(self, workspace_id: str, run_id: str, memories: Sequence[NewMemory]) -> None: ...
