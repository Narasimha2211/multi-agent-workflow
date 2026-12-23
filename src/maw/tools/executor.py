"""Runs one tool call: timeout, retries, and output validation."""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue, ValidationError

from maw.schemas.enums import RiskLevel, ToolExecutionStatus
from maw.tools.base import Tool, ToolContext, ToolError

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResult:
    status: ToolExecutionStatus  # never STARTED
    output: dict[str, JsonValue] | None = None
    error: str | None = None
    attempts: int = 1
    duration_ms: int = 0


class ToolExecutor:
    def __init__(
        self,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        base_delay_s: float = 0.5,
    ) -> None:
        self._sleep = sleep
        self._clock = clock
        self._base_delay_s = base_delay_s

    def execute(self, tool: Tool, args: dict[str, JsonValue], context: ToolContext) -> ToolResult:
        """Never raises for a tool failure. A risky tool that may have acted comes back as ``UNKNOWN``."""
        started = self._clock()

        def result(status: ToolExecutionStatus, attempts: int, **fields: object) -> ToolResult:
            duration_ms = round((self._clock() - started) * 1000)
            return ToolResult(status=status, attempts=attempts, duration_ms=duration_ms, **fields)  # type: ignore[arg-type]

        spec = tool.spec
        try:
            parsed = spec.input_model.model_validate(args)
        except ValidationError as exc:
            return result(ToolExecutionStatus.FAILED, 1, error=f"invalid arguments: {exc}")

        attempt = 1
        while True:
            try:
                output = _run_with_timeout(tool, parsed, context)
                if not isinstance(output, spec.output_model):
                    raise TypeError(f"{spec.name} returned {type(output).__name__}")
                return result(ToolExecutionStatus.SUCCEEDED, attempt, output=output.model_dump(mode="json"))
            except ToolError as exc:
                if exc.outcome_unknown and spec.risk is RiskLevel.RISKY:
                    return result(ToolExecutionStatus.UNKNOWN, attempt, error=str(exc))
                if not exc.retryable or attempt >= spec.max_attempts:
                    return result(ToolExecutionStatus.FAILED, attempt, error=str(exc))
            except Exception as exc:
                log.exception("tool %s crashed", spec.name)
                status = (
                    ToolExecutionStatus.UNKNOWN
                    if spec.risk is RiskLevel.RISKY
                    else ToolExecutionStatus.FAILED
                )
                return result(status, attempt, error=f"unexpected {type(exc).__name__}")
            self._sleep(random.uniform(0, self._base_delay_s * 2**attempt))  # noqa: S311 - jitter
            attempt += 1


def _run_with_timeout(tool: Tool, args: BaseModel, context: ToolContext) -> BaseModel:
    """Python cannot stop a thread, so a timed-out call may still finish later.

    Its result is discarded, and for risky tools the outcome counts as unknown. Tools also set their own I/O
    timeouts, so threads do end.
    """
    results: queue.Queue[BaseModel | Exception] = queue.Queue(maxsize=1)

    def target() -> None:
        try:
            results.put(tool.run(args, context))
        except Exception as exc:
            results.put(exc)

    threading.Thread(target=target, name=f"tool-{tool.spec.name}", daemon=True).start()
    try:
        outcome = results.get(timeout=tool.spec.timeout_s)
    except queue.Empty:
        raise ToolError(
            f"timed out after {tool.spec.timeout_s:g}s", retryable=True, outcome_unknown=True
        ) from None
    if isinstance(outcome, Exception):
        raise outcome
    return outcome
