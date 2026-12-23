"""Semantic memory contracts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from sqlalchemy import Connection

from maw.schemas.memory import MemoryHit, NewMemory


class MemoryStore(Protocol):
    """What the graph sees. Failures may raise anything: memory is optional, and a run goes on without it."""

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        """Relevant memories of this workspace only, best first, already limited to a prompt-sized number."""
        ...

    def save(self, workspace_id: str, run_id: str, memories: Sequence[NewMemory]) -> None: ...


class SharedMemory(Protocol):
    """One per process. ``runtime.stores.LeasedMemory`` turns it into a ``MemoryStore`` for one run."""

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]: ...

    def save(
        self,
        workspace_id: str,
        run_id: str,
        memories: Sequence[NewMemory],
        *,
        fence: Callable[[Connection], object],
    ) -> None:
        """``fence`` runs in the saving transaction and raises if this worker no longer owns the run."""
        ...

    def index_pending(self) -> int:
        """Index memories whose indexing failed earlier. Returns how many were done."""
        ...
