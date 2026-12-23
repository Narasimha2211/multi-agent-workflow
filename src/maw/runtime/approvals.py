"""Deciding, expiring, and superseding approvals.

Every function locks the run before touching its approvals. One lock order means no deadlocks, and a decision,
an expiry, and a cancellation that arrive together are applied one at a time.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select, update

from maw.db.models import Approval, WorkflowRun
from maw.jsontext import clean_text
from maw.runtime.events import EventLog, Transaction
from maw.schemas.enums import ApprovalStatus, RunStatus
from maw.schemas.events import ApprovalResolved, RunStatusChanged


class ApprovalNotFoundError(Exception):
    pass


class ApprovalClosedError(Exception):
    """The approval was already decided, expired, or superseded."""


def decide(
    events: EventLog,
    approval_id: UUID,
    *,
    approved: bool,
    feedback: str | None = None,
    decided_by: UUID | None = None,
) -> UUID:
    """Record a decision and return the run ID, for the caller to enqueue ``resume_run``. First one wins."""
    status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
    with events.transaction() as tx:
        run_id = tx.conn.scalar(select(Approval.run_id).where(Approval.id == approval_id))
        if run_id is None:
            raise ApprovalNotFoundError(str(approval_id))
        run_status = lock_run(tx, run_id)
        updated = tx.conn.execute(
            update(Approval)
            .where(
                Approval.id == approval_id,
                Approval.status == ApprovalStatus.PENDING,
                Approval.expires_at > func.now(),
            )
            .values(
                status=status,
                feedback=clean_text(feedback) if feedback else None,
                decided_by=decided_by,
                decided_at=func.now(),
            )
            .returning(Approval.id)
        ).one_or_none()
        if updated is None or run_status != RunStatus.AWAITING_APPROVAL:
            raise ApprovalClosedError(str(approval_id))
        tx.emit(run_id, ApprovalResolved(approval_id=approval_id, status=status))
    return run_id


def expire(events: EventLog, approval_id: UUID, run_id: UUID) -> bool:
    """End a run whose approval was never answered. False if someone decided or cancelled first."""
    with events.transaction() as tx:
        if lock_run(tx, run_id) != RunStatus.AWAITING_APPROVAL:
            return False
        updated = tx.conn.execute(
            update(Approval)
            .where(
                Approval.id == approval_id,
                Approval.status == ApprovalStatus.PENDING,
                Approval.expires_at <= func.now(),
            )
            .values(status=ApprovalStatus.EXPIRED)
            .returning(Approval.id)
        ).one_or_none()
        if updated is None:
            return False
        error = "nobody answered the approval request in time"
        tx.conn.execute(
            update(WorkflowRun)
            .where(WorkflowRun.id == run_id)
            .values(status=RunStatus.EXPIRED, error=error, finished_at=func.now())
        )
        tx.emit(run_id, ApprovalResolved(approval_id=approval_id, status=ApprovalStatus.EXPIRED))
        tx.emit(run_id, RunStatusChanged(status=RunStatus.EXPIRED, error=error))
    return True


def supersede_pending(tx: Transaction, run_id: UUID) -> None:
    """Close open approvals of a run that is ending. The caller holds the run lock."""
    closed = tx.conn.scalars(
        update(Approval)
        .where(Approval.run_id == run_id, Approval.status == ApprovalStatus.PENDING)
        .values(status=ApprovalStatus.SUPERSEDED)
        .returning(Approval.id)
    ).all()
    for approval_id in closed:
        tx.emit(run_id, ApprovalResolved(approval_id=approval_id, status=ApprovalStatus.SUPERSEDED))


def lock_run(tx: Transaction, run_id: UUID) -> str | None:
    """Lock the run row and return its status, or None if it does not exist."""
    return tx.conn.scalar(select(WorkflowRun.status).where(WorkflowRun.id == run_id).with_for_update())
