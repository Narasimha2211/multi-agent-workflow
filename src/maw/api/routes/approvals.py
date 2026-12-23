from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from maw.api.auth import Approver, Principal, Reader
from maw.api.errors import not_found
from maw.api.services import Services, ServicesDep
from maw.db.repositories import approvals as queries
from maw.runtime import approvals
from maw.schemas.api import ApprovalView, ApproveRequest, Page, RejectRequest
from maw.schemas.enums import ApprovalStatus

router = APIRouter(prefix="/v1/approvals", tags=["approvals"])


@router.get("")
async def list_approvals(
    caller: Reader,
    services: ServicesDep,
    status: ApprovalStatus = ApprovalStatus.PENDING,
    run_id: UUID | None = None,
    before: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> Page[ApprovalView]:
    async with services.engine.connect() as conn:
        return await queries.list_approvals(
            conn, caller.workspace_id, status=status, run_id=run_id, before=before, limit=limit
        )


@router.post("/{approval_id}/approve")
async def approve(
    approval_id: UUID, caller: Approver, services: ServicesDep, body: ApproveRequest | None = None
) -> ApprovalView:
    """The first decision counts. Any later one gets a 409."""
    return await _decide(
        services, caller, approval_id, approved=True, feedback=body.feedback if body else None
    )


@router.post("/{approval_id}/reject")
async def reject(
    approval_id: UUID, caller: Approver, services: ServicesDep, body: RejectRequest | None = None
) -> ApprovalView:
    """The first decision counts. Any later one gets a 409."""
    return await _decide(
        services, caller, approval_id, approved=False, feedback=body.feedback if body else None
    )


async def _decide(
    services: Services, caller: Principal, approval_id: UUID, *, approved: bool, feedback: str | None
) -> ApprovalView:
    await _load(services, caller, approval_id)  # 404 unless it is in the caller's workspace
    run_id = await services.events.transact(
        lambda tx: approvals.decide(
            tx, approval_id, approved=approved, feedback=feedback, decided_by=caller.key_id
        )
    )
    await services.enqueue(lambda: services.queue.resume(run_id, approval_id))
    return await _load(services, caller, approval_id)


async def _load(services: Services, caller: Principal, approval_id: UUID) -> ApprovalView:
    async with services.engine.connect() as conn:
        approval = await queries.get_approval(conn, caller.workspace_id, approval_id)
    if approval is None:
        raise not_found("approval")
    return approval
