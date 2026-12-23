"""What a human is asked to decide, and the decision."""

from __future__ import annotations

from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, JsonValue

from maw.hashing import json_sha256
from maw.schemas.base import MediumText, Sha256Hex, StrictModel, ToolName
from maw.schemas.enums import ApprovalKind
from maw.schemas.plan import TaskId
from maw.schemas.review import Review


class _ToolPayload(StrictModel):
    task_id: TaskId
    tool_call_id: str = Field(min_length=1)
    tool_name: ToolName
    args: dict[str, JsonValue]
    args_hash: Sha256Hex

    @classmethod
    def for_call(cls, *, task_id: str, tool_call_id: str, tool_name: str, args: dict[str, JsonValue]) -> Self:
        return cls(
            task_id=task_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=args,
            args_hash=json_sha256(args),
        )

    def covers(self, *, tool_call_id: str, tool_name: str, args: dict[str, JsonValue]) -> bool:
        """Whether this approval is for exactly this call."""
        return (self.tool_call_id, self.tool_name, self.args_hash) == (
            tool_call_id,
            tool_name,
            json_sha256(args),
        )


class ToolCallApproval(_ToolPayload):
    """A risky tool is about to run."""

    kind: Literal[ApprovalKind.TOOL_CALL] = ApprovalKind.TOOL_CALL

    @property
    def dedupe_key(self) -> str:
        return f"{self.kind}:{self.tool_call_id}"


class UnknownOutcomeApproval(_ToolPayload):
    """A risky tool started, but the worker died before recording its result."""

    kind: Literal[ApprovalKind.TOOL_OUTCOME_UNKNOWN] = ApprovalKind.TOOL_OUTCOME_UNKNOWN

    @property
    def dedupe_key(self) -> str:
        return f"{self.kind}:{self.tool_call_id}"


class ReviewApproval(StrictModel):
    """The reviewer was unsure, or the task ran out of revisions."""

    kind: Literal[ApprovalKind.REVIEW] = ApprovalKind.REVIEW
    task_id: TaskId
    revision: int = Field(ge=0)
    output: str
    review: Review

    @property
    def dedupe_key(self) -> str:
        return f"{self.kind}:{self.task_id}:{self.revision}"


ApprovalPayload = Annotated[
    ToolCallApproval | UnknownOutcomeApproval | ReviewApproval, Field(discriminator="kind")
]


class ApprovalDecision(StrictModel):
    """The value passed to ``Command(resume=...)``."""

    approval_id: UUID
    approved: bool
    feedback: MediumText | None = None
    # Copied from the approval the human saw. The tool runs only if its arguments still match.
    args_hash: Sha256Hex | None = None
