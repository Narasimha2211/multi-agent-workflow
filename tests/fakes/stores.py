"""In-memory versions of what the runtime stores in Postgres and Chroma."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from sqlalchemy import Connection

from maw.llm.metering import UsageRecord
from maw.schemas.enums import ToolExecutionStatus
from maw.schemas.memory import MemoryHit, NewMemory
from maw.tools.executor import ToolResult
from maw.tools.ledger import PriorExecution, ToolCallRecord


class FakeLedger:
    """Implements ``ToolLedger``. Seed ``rows`` to simulate a call that began before a crash."""

    def __init__(self) -> None:
        self.rows: dict[str, ToolResult | None] = {}
        self.records: list[ToolCallRecord] = []

    def begin(self, record: ToolCallRecord) -> PriorExecution | None:
        if record.execution_id in self.rows:
            result = self.rows[record.execution_id]
            return PriorExecution(
                status=result.status if result else ToolExecutionStatus.STARTED, result=result
            )
        self.rows[record.execution_id] = None
        self.records.append(record)
        return None

    def finish(self, record: ToolCallRecord, result: ToolResult) -> None:
        assert record.execution_id in self.rows, "finish without begin"
        self.rows[record.execution_id] = result


class FakeMemory:
    """Implements ``MemoryStore``."""

    def __init__(self, hits: Sequence[MemoryHit] = (), *, error: Exception | None = None) -> None:
        self._hits = hits
        self._error = error
        self.saved: list[tuple[str, str, NewMemory]] = []

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        if self._error:
            raise self._error
        return self._hits

    def save(self, workspace_id: str, run_id: str, memories: Sequence[NewMemory]) -> None:
        if self._error:
            raise self._error
        self.saved += [(workspace_id, run_id, memory) for memory in memories]


class NullMemory:
    """Implements ``SharedMemory`` and remembers nothing."""

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        return ()

    def save(
        self,
        workspace_id: str,
        run_id: str,
        memories: Sequence[NewMemory],
        *,
        fence: Callable[[Connection], object],
    ) -> None: ...

    def index_pending(self) -> int:
        return 0


class FakeUsageSink:
    """Implements ``UsageSink``."""

    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def record(self, record: UsageRecord) -> None:
        self.records.append(record)
