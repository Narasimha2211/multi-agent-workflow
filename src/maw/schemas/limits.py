"""Hard caps for one run."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from maw.schemas.base import StrictModel

Steps = Annotated[int, Field(ge=1, le=500)]
Revisions = Annotated[int, Field(ge=0, le=10)]
ToolCalls = Annotated[int, Field(ge=0, le=50)]
Tokens = Annotated[int, Field(ge=1_000, le=2_000_000)]
Seconds = Annotated[int, Field(ge=10, le=7_200)]


class RunLimitOverrides(StrictModel):
    """Limits a request may set. Omitted fields keep the server default."""

    max_steps: Steps | None = None
    max_revisions_per_task: Revisions | None = None
    max_human_revisions: Revisions | None = None
    max_tool_calls_per_task: ToolCalls | None = None
    max_tokens: Tokens | None = None
    max_active_seconds: Seconds | None = None


class RunLimits(StrictModel):
    """Resolved limits, frozen into the run when it is submitted."""

    max_steps: Steps = 100
    max_revisions_per_task: Revisions = 2
    max_human_revisions: Revisions = 2
    max_tool_calls_per_task: ToolCalls = 6
    max_tokens: Tokens = 100_000
    max_active_seconds: Seconds = 900

    def tightened_by(self, overrides: RunLimitOverrides | None) -> RunLimits:
        """Apply overrides. A value above the server default is capped to it."""
        if overrides is None:
            return self
        defaults: dict[str, int] = self.model_dump()
        requested: dict[str, int] = overrides.model_dump(exclude_none=True)
        return RunLimits(**{name: min(value, requested.get(name, value)) for name, value in defaults.items()})
