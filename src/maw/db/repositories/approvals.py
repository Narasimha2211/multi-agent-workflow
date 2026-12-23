"""Read queries for approvals, filtered by the workspace of their run."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import RowMapping, Select, select, tuple_
from sqlalchemy.ext.asyncio import AsyncConnection

from maw.db.models import Approval, WorkflowRun
from maw.schemas.api import ApprovalView, Page
from maw.schemas.approval import ApprovalPayload
from maw.schemas.enums import ApprovalStatus

# Review payloads hold strict LLM models, which read enums and tuples only from JSON.
_PAYLOAD: TypeAdapter[ApprovalPayload] = TypeAdapter(ApprovalPayload)


def _in_workspace(workspace_id: UUID) -> Select[*tuple[Any, ...]]:
    return (
        select(
            Approval.id,
            Approval.run_id,
            Approval.status,
            Approval.payload,
            Approval.feedback,
            Approval.created_at,
            Approval.expires_at,
            Approval.decided_at,
        )
        .join(WorkflowRun, WorkflowRun.id == Approval.run_id)
        .where(WorkflowRun.workspace_id == workspace_id)
    )


def _view(row: RowMapping) -> ApprovalView:
    return ApprovalView.model_validate(
        {**row, "payload": _PAYLOAD.validate_json(json.dumps(row["payload"]))},
    )


async def get_approval(conn: AsyncConnection, workspace_id: UUID, approval_id: UUID) -> ApprovalView | None:
    query = _in_workspace(workspace_id).where(Approval.id == approval_id)
    row = (await conn.execute(query)).mappings().one_or_none()
    return None if row is None else _view(row)


async def list_approvals(
    conn: AsyncConnection,
    workspace_id: UUID,
    *,
    status: ApprovalStatus,
    run_id: UUID | None,
    before: UUID | None,
    limit: int,
) -> Page[ApprovalView]:
    query = _in_workspace(workspace_id).where(Approval.status == status)
    if run_id is not None:
        query = query.where(Approval.run_id == run_id)
    if before is not None:
        cursor = (
            select(Approval.created_at, Approval.id)
            .join(WorkflowRun, WorkflowRun.id == Approval.run_id)
            .where(Approval.id == before, WorkflowRun.workspace_id == workspace_id)
        )
        query = query.where(tuple_(Approval.created_at, Approval.id) < cursor.scalar_subquery())
    query = query.order_by(Approval.created_at.desc(), Approval.id.desc()).limit(limit + 1)
    rows = (await conn.execute(query)).mappings().all()
    items = tuple(_view(row) for row in rows[:limit])
    return Page(items=items, next_cursor=items[-1].id if len(rows) > limit else None)
