"""Tool contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel

from maw.llm.base import ToolDefinition
from maw.schemas.enums import RiskLevel


class ToolError(Exception):
    """A tool failed.

    ``retryable``: trying again may work and is safe.
    ``outcome_unknown``: the side effect may have happened, e.g. a POST whose response never arrived.
    """

    def __init__(self, message: str, *, retryable: bool = False, outcome_unknown: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.outcome_unknown = outcome_unknown


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolContext:
    """Who is calling. Comes from the run, never from the model."""

    run_id: str
    workspace_id: str
    execution_id: str  # stable across crashes and resumes, so it can serve as an idempotency key


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolSpec:
    """Everything the executor needs to know about a tool, fixed in code."""

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    risk: RiskLevel
    timeout_s: float = 30.0
    max_attempts: int = 1

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.risk is RiskLevel.RISKY and self.max_attempts != 1:
            raise ValueError("risky tools must not retry automatically")

    def definition(self) -> ToolDefinition:
        """The model's view. Risk is left out on purpose."""
        return ToolDefinition(
            name=self.name, description=self.description, parameters=self.input_model.model_json_schema()
        )


class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    # ``args`` is an instance of ``spec.input_model``. It is Any because a registry holds tools with different
    # input types; the executor is the only caller and always validates first.
    def run(self, args: Any, context: ToolContext) -> BaseModel:
        """Return a ``spec.output_model``. Raises ``ToolError``."""
        ...
