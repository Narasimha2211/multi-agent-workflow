"""Finds work that got lost and hands it back to the queue.

The database records what should happen, and a queue message is only a hint to do it now. Messages can vanish
between a commit and an enqueue, when Redis restarts, or when a worker dies. Sweeping twice, or from two
processes, is safe: the lease decides who runs, and approvals change state under a lock.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol
from uuid import UUID

from sqlalchemy import Engine, func, or_, select, update

from maw.db.models import Approval, WorkflowRun
from maw.runtime.approvals import expire
from maw.runtime.events import EventLog
from maw.runtime.lease import expired
from maw.schemas.enums import ApprovalStatus, RunStatus

log = logging.getLogger(__name__)

# How long a normal message may take before it counts as lost.
GRACE = timedelta(seconds=60)
BATCH = 100


class Queue(Protocol):
    def start(self, run_id: UUID) -> None: ...

    def resume(self, run_id: UUID, approval_id: UUID) -> None: ...

    def recover(self, run_id: UUID) -> None: ...


@dataclass(frozen=True, slots=True)
class SweepReport:
    started: int = 0
    recovered: int = 0
    resumed: int = 0
    expired: int = 0


def sweep(engine: Engine, events: EventLog, queue: Queue) -> SweepReport:
    queued = _claim_stale_queued(engine)
    for run_id in queued:
        queue.start(run_id)

    with engine.connect() as conn:
        dead = conn.scalars(
            select(WorkflowRun.id)
            .where(WorkflowRun.status == RunStatus.RUNNING, expired())
            .order_by(WorkflowRun.lease_expires_at)
            .limit(BATCH)
        ).all()
        decided = conn.execute(
            select(Approval.run_id, Approval.id)
            .join(WorkflowRun, WorkflowRun.id == Approval.run_id)
            .where(
                WorkflowRun.status == RunStatus.AWAITING_APPROVAL,
                Approval.decided_at < func.now() - GRACE,
                Approval.consumed_at.is_(None),
            )
            .order_by(Approval.decided_at)
            .limit(BATCH)
        ).all()
        unanswered = conn.execute(
            select(Approval.id, Approval.run_id)
            .where(Approval.status == ApprovalStatus.PENDING, Approval.expires_at <= func.now())
            .order_by(Approval.expires_at)
            .limit(BATCH)
        ).all()
    for run_id in dead:
        queue.recover(run_id)
    for run_id, approval_id in decided:
        queue.resume(run_id, approval_id)
    closed = sum(expire(events, approval_id, run_id) for approval_id, run_id in unanswered)

    report = SweepReport(started=len(queued), recovered=len(dead), resumed=len(decided), expired=closed)
    if report != SweepReport():
        log.info("sweep: %s", report)
    return report


def _claim_stale_queued(engine: Engine) -> list[UUID]:
    """Touching ``updated_at`` spaces out repeats, so a backlog does not flood the queue with duplicates."""
    stale = (
        select(WorkflowRun.id)
        .where(
            WorkflowRun.status == RunStatus.QUEUED,
            WorkflowRun.updated_at < func.now() - GRACE,
            or_(WorkflowRun.not_before.is_(None), WorkflowRun.not_before < func.now()),
        )
        .order_by(WorkflowRun.updated_at)
        .limit(BATCH)
        .with_for_update(skip_locked=True)
    )
    with engine.begin() as conn:
        return list(
            conn.scalars(
                update(WorkflowRun)
                .where(WorkflowRun.id.in_(stale))
                .values(updated_at=func.now())
                .returning(WorkflowRun.id)
            )
        )
