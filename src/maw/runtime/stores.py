"""Postgres versions of the stores the graph writes to. Each is bound to one run and its lease."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as upsert

from maw.db.models import LLMCall, ToolExecution
from maw.jsontext import clean_json, clean_text
from maw.llm.metering import UsageRecord
from maw.memory.base import SharedMemory
from maw.runtime.lease import Lease, LeaseLost
from maw.schemas.enums import RiskLevel, ToolExecutionStatus
from maw.schemas.memory import MemoryHit, NewMemory
from maw.tools.executor import ToolResult
from maw.tools.ledger import PriorExecution, ToolCallRecord


class PostgresUsageSink:
    """Not fenced: tokens were spent even if the lease was lost meanwhile."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def record(self, record: UsageRecord) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                insert(LLMCall).values(
                    run_id=UUID(record.run_id),
                    node=record.node,
                    model_requested=record.model_requested,
                    model_served=record.model_served,
                    input_tokens=record.usage.input_tokens,
                    output_tokens=record.usage.output_tokens,
                    latency_ms=record.latency_ms,
                    status=record.status,
                    error=clean_text(record.error) if record.error else None,
                )
            )


class PostgresToolLedger:
    """Implements ``ToolLedger``. Both methods lock the run first, so only the lease holder can use them."""

    def __init__(self, engine: Engine, lease: Lease) -> None:
        self._engine = engine
        self._lease = lease

    def begin(self, record: ToolCallRecord) -> PriorExecution | None:
        run_id = UUID(record.run_id)
        with self._engine.begin() as conn:
            self._lease.lock(conn)
            created = conn.execute(
                upsert(ToolExecution)
                .values(
                    run_id=run_id,
                    tool_call_id=record.execution_id,
                    task_id=record.task_id,
                    tool_name=record.tool_name,
                    risk=record.risk,
                    approval_id=UUID(record.approval_id) if record.approval_id else None,
                    args=record.args,
                    args_hash=record.args_hash,
                    lease_epoch=self._lease.epoch,
                )
                .on_conflict_do_nothing(index_elements=["run_id", "tool_call_id"])
                .returning(ToolExecution.id)
            ).one_or_none()
            if created is not None:
                return None
            row = conn.execute(
                select(ToolExecution.__table__).where(
                    ToolExecution.run_id == run_id, ToolExecution.tool_call_id == record.execution_id
                )
            ).one()
            status = ToolExecutionStatus(row.status)
            if status is not ToolExecutionStatus.STARTED:
                result = ToolResult(
                    status=status,
                    output=row.output,
                    error=row.error,
                    attempts=row.attempts,
                    duration_ms=row.duration_ms or 0,
                )
                return PriorExecution(status=status, result=result)
            # Take the row over, so only this worker can finish it. A safe tool is about to run again.
            conn.execute(
                update(ToolExecution)
                .where(ToolExecution.id == row.id)
                .values(
                    lease_epoch=self._lease.epoch,
                    attempts=row.attempts + (record.risk is RiskLevel.SAFE),
                )
            )
            return PriorExecution(status=status, result=None)

    def finish(self, record: ToolCallRecord, result: ToolResult) -> None:
        with self._engine.begin() as conn:
            self._lease.lock(conn)
            updated = conn.execute(
                update(ToolExecution)
                .where(
                    ToolExecution.run_id == UUID(record.run_id),
                    ToolExecution.tool_call_id == record.execution_id,
                    ToolExecution.lease_epoch == self._lease.epoch,
                    ToolExecution.status == ToolExecutionStatus.STARTED,
                )
                .values(
                    status=result.status,
                    output=clean_json(result.output),
                    error=clean_text(result.error) if result.error else None,
                    attempts=ToolExecution.attempts + result.attempts - 1,
                    duration_ms=result.duration_ms,
                    finished_at=func.now(),
                )
                .returning(ToolExecution.id)
            ).one_or_none()
            if updated is None:
                raise LeaseLost(record.run_id)


class LeasedMemory:
    """Implements ``MemoryStore`` for one run. Only the lease holder can save."""

    def __init__(self, memory: SharedMemory, lease: Lease) -> None:
        self._memory = memory
        self._lease = lease

    def search(self, workspace_id: str, query: str) -> Sequence[MemoryHit]:
        return self._memory.search(workspace_id, query)

    def save(self, workspace_id: str, run_id: str, memories: Sequence[NewMemory]) -> None:
        self._memory.save(workspace_id, run_id, memories, fence=self._lease.lock)
