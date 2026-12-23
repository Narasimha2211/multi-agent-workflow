"""The reviewer's output. It is an assessment only: ``graph.routing`` decides what happens next."""

from __future__ import annotations

from pydantic import Field

from maw.schemas.base import LLMModel, MediumText, ShortText
from maw.schemas.plan import Task


class CriterionResult(LLMModel):
    criterion: int = Field(ge=1, description="Number of the acceptance criterion, starting at 1.")
    passed: bool
    evidence: ShortText = Field(description="What in the output supports this verdict.")


class Review(LLMModel):
    criteria: tuple[CriterionResult, ...] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1, description="How certain you are that these verdicts are right.")
    feedback: MediumText = Field(description="What to change, or why the output is acceptable.")

    @property
    def all_passed(self) -> bool:
        return all(result.passed for result in self.criteria)

    def check_covers(self, task: Task) -> None:
        """Raise ``ValueError`` unless every criterion of ``task`` was assessed exactly once.

        Without this, a reviewer could approve a result by skipping the criterion it fails.
        """
        expected = list(range(1, len(task.acceptance_criteria) + 1))
        if (actual := sorted(result.criterion for result in self.criteria)) != expected:
            raise ValueError(f"review must assess criteria {expected} exactly once, got {actual}")
