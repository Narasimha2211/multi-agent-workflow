"""Record of tool calls, written before each call so a lost result can be detected after a crash."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from maw.schemas.enums import RiskLevel, ToolExecutionStatus
from maw.tools.executor import ToolResult


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallRecord:
    run_id: str
    execution_id: str
    task_id: str
    tool_name: str
    risk: RiskLevel
    args: dict[str, JsonValue]
    args_hash: str
    approval_id: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class PriorExecution:
    """An earlier attempt at the same call. ``result`` is None if it started but never finished."""

    status: ToolExecutionStatus
    result: ToolResult | None


class ToolLedger(Protocol):
    def begin(self, record: ToolCallRecord) -> PriorExecution | None:
        """Durably record that the call is starting. Returns the earlier attempt if there was one."""
        ...

    def finish(self, record: ToolCallRecord, result: ToolResult) -> None: ...
