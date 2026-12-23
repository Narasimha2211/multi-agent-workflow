"""Submitting and cancelling runs. Shared by the API and the runner."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as upsert

from maw.db.models import WorkflowRun
from maw.graph.state import GRAPH_VERSION
from maw.runtime.approvals import lock_run, supersede_pending
from maw.runtime.events import Transaction
from maw.schemas.enums import RunStatus
from maw.schemas.events import RunStatusChanged
from maw.schemas.limits import RunLimits


class IdempotencyConflictError(Exception):
    """The idempotency key was already used for a different request."""


@dataclass(frozen=True, slots=True)
class Submission:
    run_id: UUID
    created: bool  # False: an earlier request with this idempotency key created it


def submit(
    tx: Transaction,
    *,
    workspace_id: UUID,
    goal: str,
    limits: RunLimits,
    idempotency_key: str | None,
    request_hash: str,
) -> Submission:
    """Store a queued run. After the commit, enqueue ``start_run`` if it was created."""
    # If the same key is being inserted right now, this waits for that transaction to finish.
    run_id = tx.conn.scalar(
        upsert(WorkflowRun)
        .values(
            workspace_id=workspace_id,
            goal=goal,
            limits=limits.model_dump(),
            graph_version=GRAPH_VERSION,
            idempotency_key=idempotency_key,
            request_hash=request_hash if idempotency_key is not None else None,
        )
        .on_conflict_do_nothing(index_elements=["workspace_id", "idempotency_key"])
        .returning(WorkflowRun.id)
    )
    if run_id is not None:
        tx.emit(run_id, RunStatusChanged(status=RunStatus.QUEUED))
        return Submission(run_id, created=True)
    existing = tx.conn.execute(
        select(WorkflowRun.id, WorkflowRun.request_hash).where(
            WorkflowRun.workspace_id == workspace_id, WorkflowRun.idempotency_key == idempotency_key
        )
    ).one()
    if existing.request_hash != request_hash:
        raise IdempotencyConflictError
    return Submission(existing.id, created=False)


def cancel(tx: Transaction, run_id: UUID) -> bool:
    """Cancel now if nobody is working on the run; otherwise ask its worker to stop before the next node.

    False if the run does not exist or has already ended.
    """
    status = lock_run(tx, run_id)
    if status is None or RunStatus(status).is_terminal:
        return False
    if status == RunStatus.RUNNING:
        tx.conn.execute(update(WorkflowRun).where(WorkflowRun.id == run_id).values(cancel_requested=True))
        return True
    tx.conn.execute(
        update(WorkflowRun)
        .where(WorkflowRun.id == run_id)
        .values(status=RunStatus.CANCELLED, cancel_requested=True, finished_at=func.now())
    )
    supersede_pending(tx, run_id)
    tx.emit(run_id, RunStatusChanged(status=RunStatus.CANCELLED))
    return True
