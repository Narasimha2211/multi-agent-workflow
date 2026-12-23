"""HTTP request and response bodies."""

from __future__ import annotations

from uuid import UUID

from pydantic import AwareDatetime

from maw.schemas.approval import ApprovalPayload
from maw.schemas.base import LongText, MediumText, StrictModel
from maw.schemas.enums import ApprovalStatus, RunStatus
from maw.schemas.limits import RunLimitOverrides, RunLimits


class WorkflowCreate(StrictModel):
    goal: LongText
    limits: RunLimitOverrides | None = None


class WorkflowSummary(StrictModel):
    id: UUID
    goal: str
    status: RunStatus
    created_at: AwareDatetime
    finished_at: AwareDatetime | None


class WorkflowDetail(WorkflowSummary):
    limits: RunLimits
    tokens_used: int
    final_output: str | None
    error: str | None
    pending_approval_id: UUID | None


class ApproveRequest(StrictModel):
    feedback: MediumText | None = None


class RejectRequest(StrictModel):
    """With feedback, the agent tries again. Without it, a rejected review ends the run."""

    feedback: MediumText | None = None


class ApprovalView(StrictModel):
    id: UUID
    run_id: UUID
    status: ApprovalStatus
    payload: ApprovalPayload
    feedback: str | None
    created_at: AwareDatetime
    expires_at: AwareDatetime
    decided_at: AwareDatetime | None
