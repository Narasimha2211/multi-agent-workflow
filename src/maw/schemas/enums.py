"""Closed vocabularies. Database CHECK constraints are generated from these."""

from __future__ import annotations

from enum import StrEnum


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    LIMIT_EXCEEDED = "limit_exceeded"
    CANCELLED = "cancelled"
    EXPIRED = "expired"

    @property
    def is_terminal(self) -> bool:
        return self not in (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL)


class WorkerKind(StrEnum):
    RESEARCH = "research"
    WRITER = "writer"


class RiskLevel(StrEnum):
    SAFE = "safe"
    RISKY = "risky"  # needs human approval before every call


class ApprovalKind(StrEnum):
    TOOL_CALL = "tool_call"
    REVIEW = "review"
    TOOL_OUTCOME_UNKNOWN = "tool_outcome_unknown"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    SUPERSEDED = "superseded"  # the run was cancelled or ended first


class ToolExecutionStatus(StrEnum):
    STARTED = "started"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"  # the worker died mid-call, so the side effect may have happened


class LLMCallStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class MemoryKind(StrEnum):
    FACT = "fact"
    DECISION = "decision"
    PREFERENCE = "preference"


class ApiKeyRole(StrEnum):
    SUBMITTER = "submitter"
    APPROVER = "approver"  # may also submit
