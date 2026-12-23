"""Used until the Chroma store exists (Phase 6)."""

from __future__ import annotations

from collections.abc import Sequence

from maw.schemas.memory import MemoryHit, NewMemory


class NullMemory:
    """Implements ``MemoryStore``."""

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        return ()

    def save(self, workspace_id: str, run_id: str, memories: Sequence[NewMemory]) -> None:
        return None
