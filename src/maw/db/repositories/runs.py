"""Read queries for runs. Everything a client can name is filtered by workspace."""

from __future__ import annotations

import json
from collections.abc import Sequence
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncConnection

from maw.db.models import Approval, LLMCall, RunEventRow, WorkflowRun
from maw.schemas.api import Page, WorkflowDetail, WorkflowSummary
from maw.schemas.enums import ApprovalStatus, RunStatus
from maw.schemas.events import EventData, RunEvent

EVENT_BATCH = 500
_EVENT: TypeAdapter[EventData] = TypeAdapter(EventData)
_SUMMARY = (
    WorkflowRun.id,
    WorkflowRun.goal,
    WorkflowRun.status,
    WorkflowRun.created_at,
    WorkflowRun.finished_at,
)


async def get_run(conn: AsyncConnection, workspace_id: UUID, run_id: UUID) -> WorkflowDetail | None:
    tokens = (
        select(func.coalesce(func.sum(LLMCall.input_tokens + LLMCall.output_tokens), 0))
        .where(LLMCall.run_id == WorkflowRun.id)
        .scalar_subquery()
    )
    pending = (
        select(Approval.id)
        .where(Approval.run_id == WorkflowRun.id, Approval.status == ApprovalStatus.PENDING)
        .scalar_subquery()
    )
    query = select(
        *_SUMMARY,
        WorkflowRun.limits,
        WorkflowRun.final_output,
        WorkflowRun.error,
        tokens.label("tokens_used"),
        pending.label("pending_approval_id"),
    ).where(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
    row = (await conn.execute(query)).mappings().one_or_none()
    return None if row is None else WorkflowDetail.model_validate(dict(row))


async def list_runs(
    conn: AsyncConnection, workspace_id: UUID, *, status: RunStatus | None, before: UUID | None, limit: int
) -> Page[WorkflowSummary]:
    query = select(*_SUMMARY).where(WorkflowRun.workspace_id == workspace_id)
    if status is not None:
        query = query.where(WorkflowRun.status == status)
    if before is not None:
        cursor = select(WorkflowRun.created_at, WorkflowRun.id).where(
            WorkflowRun.id == before, WorkflowRun.workspace_id == workspace_id
        )
        query = query.where(tuple_(WorkflowRun.created_at, WorkflowRun.id) < cursor.scalar_subquery())
    query = query.order_by(WorkflowRun.created_at.desc(), WorkflowRun.id.desc()).limit(limit + 1)
    rows = (await conn.execute(query)).mappings().all()
    items = tuple(WorkflowSummary.model_validate(dict(row)) for row in rows[:limit])
    return Page(items=items, next_cursor=items[-1].id if len(rows) > limit else None)


async def last_event(conn: AsyncConnection, workspace_id: UUID, run_id: UUID) -> tuple[RunStatus, int] | None:
    """The run's status and its highest event number."""
    row = (
        await conn.execute(
            select(WorkflowRun.status, WorkflowRun.last_event_seq).where(
                WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id
            )
        )
    ).one_or_none()
    return None if row is None else (RunStatus(row.status), row.last_event_seq)


async def events_after(conn: AsyncConnection, run_id: UUID, seq: int) -> Sequence[RunEvent]:
    """The next batch of events. The caller has already checked that the run is in the caller's workspace."""
    rows = await conn.execute(
        select(RunEventRow.__table__)
        .where(RunEventRow.run_id == run_id, RunEventRow.seq > seq)
        .order_by(RunEventRow.seq)
        .limit(EVENT_BATCH)
    )
    return [
        RunEvent(
            run_id=row.run_id,
            seq=row.seq,
            node=row.node,
            created_at=row.created_at,
            data=_EVENT.validate_json(json.dumps(row.data)),
        )
        for row in rows
    ]
