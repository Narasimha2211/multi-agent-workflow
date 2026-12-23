from __future__ import annotations

import threading
from typing import Any

import pytest
from pydantic import BaseModel

from maw.schemas.enums import RiskLevel, ToolExecutionStatus
from maw.tools.base import ToolContext, ToolError
from maw.tools.executor import ToolExecutor, ToolResult
from maw.tools.registry import ToolRegistry
from tests.fakes import FakeOutput, FakeTool

CONTEXT = ToolContext(run_id="r", workspace_id="w", execution_id="e")


class Unrelated(BaseModel):
    pass


def execute(tool: FakeTool, args: dict[str, Any] | None = None) -> tuple[ToolResult, list[float]]:
    sleeps: list[float] = []
    result = ToolExecutor(sleep=sleeps.append).execute(tool, args or {"query": "q"}, CONTEXT)
    return result, sleeps


def test_retries_until_success() -> None:
    flaky = ToolError("busy", retryable=True)
    result, sleeps = execute(FakeTool(max_attempts=3, results=[flaky, flaky, FakeOutput(result="ok")]))
    assert (result.status, result.output, result.attempts) == ("succeeded", {"result": "ok"}, 3)
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    ("error", "attempts"), [(ToolError("busy", retryable=True), 3), (ToolError("bad"), 1), (KeyError("x"), 1)]
)
def test_gives_up(error: Exception, attempts: int) -> None:
    tool = FakeTool(max_attempts=3, results=[error] * 3)
    result, _ = execute(tool)
    assert (result.status, len(tool.calls)) == (ToolExecutionStatus.FAILED, attempts)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ToolError("refused"), ToolExecutionStatus.FAILED),
        (ToolError("no response", outcome_unknown=True), ToolExecutionStatus.UNKNOWN),
        (KeyError("bug"), ToolExecutionStatus.UNKNOWN),
    ],
)
def test_risky_tool_reports_an_unknown_outcome(error: Exception, status: ToolExecutionStatus) -> None:
    tool = FakeTool(risk=RiskLevel.RISKY, results=[error])
    assert execute(tool)[0].status is status
    assert len(tool.calls) == 1


@pytest.mark.parametrize(
    ("risk", "status"),
    [(RiskLevel.SAFE, ToolExecutionStatus.FAILED), (RiskLevel.RISKY, ToolExecutionStatus.UNKNOWN)],
)
def test_timeout(risk: RiskLevel, status: ToolExecutionStatus) -> None:
    release = threading.Event()

    class SlowTool(FakeTool):
        def run(self, args: BaseModel, context: ToolContext) -> BaseModel:
            release.wait(5)
            return super().run(args, context)

    try:
        result, _ = execute(SlowTool(risk=risk, timeout_s=0.02))
    finally:
        release.set()
    assert result.status is status
    assert "timed out" in (result.error or "")


def test_validates_input_and_output() -> None:
    tool = FakeTool()
    assert execute(tool, {"nope": 1})[0].status is ToolExecutionStatus.FAILED
    assert tool.calls == []
    assert execute(FakeTool(results=[Unrelated()]))[0].status is ToolExecutionStatus.FAILED


def test_registry_has_unique_names_and_a_fixed_order() -> None:
    registry = ToolRegistry([FakeTool("b"), FakeTool("a")])
    assert [tool.name for tool in registry.definitions()] == ["a", "b"]
    assert registry.get("c") is None
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([FakeTool("a"), FakeTool("a")])
