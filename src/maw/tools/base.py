"""Tool contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from maw.llm.base import ToolDefinition
from maw.schemas.enums import RiskLevel


class ToolError(Exception):
    """A tool failed. Set ``retryable`` only if the call certainly had no effect or is safe to repeat."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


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

    def run(self, args: BaseModel) -> BaseModel:
        """Take a ``spec.input_model``, return a ``spec.output_model``. Raises ``ToolError``."""
        ...
