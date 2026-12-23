"""A tool that replays results."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from maw.schemas.base import StrictModel
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext, ToolSpec


class FakeInput(StrictModel):
    query: str


class FakeOutput(StrictModel):
    result: str


class FakeTool:
    """Implements ``Tool``. Returns (or raises) each result in order, then echoes the query. Records calls."""

    def __init__(
        self,
        name: str = "fake_tool",
        *,
        risk: RiskLevel = RiskLevel.SAFE,
        results: Iterable[BaseModel | Exception] = (),
        max_attempts: int = 1,
        timeout_s: float = 1.0,
    ) -> None:
        self.spec = ToolSpec(
            name=name,
            description="A fake tool for tests.",
            input_model=FakeInput,
            output_model=FakeOutput,
            risk=risk,
            timeout_s=timeout_s,
            max_attempts=max_attempts,
        )
        self._results = list(results)
        self.calls: list[FakeInput] = []
        self.contexts: list[ToolContext] = []

    def run(self, args: BaseModel, context: ToolContext) -> BaseModel:
        if not isinstance(args, FakeInput):
            raise AssertionError(f"expected validated FakeInput, got {type(args).__name__}")
        self.calls.append(args)
        self.contexts.append(context)
        if not self._results:
            return FakeOutput(result=f"{self.spec.name}: {args.query}")
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result
