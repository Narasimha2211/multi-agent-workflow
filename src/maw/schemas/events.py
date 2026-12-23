"""Run events: the audit trail and the live stream."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field

from maw.schemas.base import StrictModel
from maw.schemas.enums import ApprovalKind, ApprovalStatus, RiskLevel, RunStatus, ToolExecutionStatus
from maw.schemas.plan import Plan
from maw.schemas.review import Review


class RunStatusChanged(StrictModel):
    type: Literal["run.status"] = "run.status"
    status: RunStatus
    error: str | None = None


class NodeStarted(StrictModel):
    type: Literal["node.started"] = "node.started"
    node: str
    step: int = Field(ge=0)


class NodeFinished(StrictModel):
    type: Literal["node.finished"] = "node.finished"
    node: str
    step: int = Field(ge=0)
    tokens_used: int = Field(ge=0)


class MemoryRetrieved(StrictModel):
    type: Literal["memory.retrieved"] = "memory.retrieved"
    memory_ids: tuple[UUID, ...]


class PlanCreated(StrictModel):
    type: Literal["plan.created"] = "plan.created"
    plan: Plan


class ToolStarted(StrictModel):
    type: Literal["tool.started"] = "tool.started"
    task_id: str
    tool_call_id: str
    tool_name: str
    risk: RiskLevel


class ToolFinished(StrictModel):
    type: Literal["tool.finished"] = "tool.finished"
    tool_call_id: str
    status: ToolExecutionStatus
    duration_ms: int = Field(ge=0)
    error: str | None = None


class ReviewCompleted(StrictModel):
    type: Literal["review.completed"] = "review.completed"
    task_id: str
    revision: int = Field(ge=0)
    review: Review


class ApprovalRequested(StrictModel):
    type: Literal["approval.requested"] = "approval.requested"
    approval_id: UUID
    kind: ApprovalKind


class ApprovalResolved(StrictModel):
    type: Literal["approval.resolved"] = "approval.resolved"
    approval_id: UUID
    status: ApprovalStatus


EventData = Annotated[
    RunStatusChanged
    | NodeStarted
    | NodeFinished
    | MemoryRetrieved
    | PlanCreated
    | ToolStarted
    | ToolFinished
    | ReviewCompleted
    | ApprovalRequested
    | ApprovalResolved,
    Field(discriminator="type"),
]


class RunEvent(StrictModel):
    """``seq`` increases by one per run, so clients can resume and deduplicate."""

    run_id: UUID
    seq: int = Field(ge=1)
    node: str | None = None
    created_at: AwareDatetime
    data: EventData
