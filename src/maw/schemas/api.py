"""HTTP request and response bodies."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from pydantic import AwareDatetime, BeforeValidator

from maw.jsontext import clean_text
from maw.schemas.approval import ApprovalPayload
from maw.schemas.base import LongText, MediumText, StrictModel
from maw.schemas.enums import ApprovalStatus, RunStatus
from maw.schemas.limits import RunLimitOverrides, RunLimits


def _clean(value: Any) -> Any:
    return clean_text(value) if isinstance(value, str) else value


# Cleaned before the length check, so text made only of rejected characters counts as empty.
Goal = Annotated[LongText, BeforeValidator(_clean)]
Feedback = Annotated[MediumText, BeforeValidator(_clean)]


class WorkflowCreate(StrictModel):
    goal: Goal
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
    feedback: Feedback | None = None


class RejectRequest(StrictModel):
    """With feedback, the agent tries again. Without it, a rejected review ends the run."""

    feedback: Feedback | None = None


class ApprovalView(StrictModel):
    id: UUID
    run_id: UUID
    status: ApprovalStatus
    payload: ApprovalPayload
    feedback: str | None
    created_at: AwareDatetime
    expires_at: AwareDatetime
    decided_at: AwareDatetime | None


class Page[T](StrictModel):
    """Newest first. Pass ``next_cursor`` as ``before`` to get the next page."""

    items: tuple[T, ...]
    next_cursor: UUID | None
