"""Counts tokens and enforces the run's token budget around every model call."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from maw.llm.base import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMTruncatedError,
    Message,
    ToolDefinition,
    Usage,
)
from maw.schemas.enums import LLMCallStatus

# With less room than this, an answer would almost certainly be cut off.
MIN_OUTPUT_TOKENS = 1_024
_CHARS_PER_TOKEN = 3  # deliberately pessimistic; English text averages closer to 4


class TokenBudgetExceeded(Exception):
    """The next call does not fit in the run's token budget."""


@dataclass(frozen=True, slots=True)
class ModelHandle:
    """A client and the model one agent role uses."""

    client: LLMClient
    name: str
    max_output_tokens: int = 16_000


@dataclass(frozen=True, slots=True, kw_only=True)
class UsageRecord:
    """One row of ``llm_calls``."""

    run_id: str
    node: str
    model_requested: str
    model_served: str | None
    usage: Usage
    latency_ms: int
    status: LLMCallStatus
    error: str | None


class UsageSink(Protocol):
    def record(self, record: UsageRecord) -> None: ...


class TokenMeter:
    """Makes the model calls of one node execution."""

    def __init__(
        self,
        *,
        run_id: str,
        node: str,
        used: int,
        limit: int,
        sink: UsageSink,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_id = run_id
        self._node = node
        self._used_before = used
        self._limit = limit
        self._sink = sink
        self._clock = clock
        self.spent = 0

    def call(
        self,
        model: ModelHandle,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] = (),
        require_tool: str | None = None,
        allow_tool_calls: bool = True,
    ) -> LLMResponse:
        """Raises ``LLMError``, or ``TokenBudgetExceeded`` before spending anything if the call cannot fit."""
        remaining = self._limit - self._used_before - self.spent
        available = remaining - estimate_tokens(messages, tools)
        if available < MIN_OUTPUT_TOKENS:
            raise TokenBudgetExceeded(f"token budget of {self._limit} is used up ({max(remaining, 0)} left)")
        max_output_tokens = min(model.max_output_tokens, available)
        request = LLMRequest(
            model=model.name,
            messages=tuple(messages),
            tools=tuple(tools),
            require_tool=require_tool,
            allow_tool_calls=allow_tool_calls,
            max_output_tokens=max_output_tokens,
        )
        started = self._clock()
        try:
            response = model.client.complete(request)
        except LLMError as exc:
            self._record(model.name, None, exc.usage, started, error=str(exc))
            if isinstance(exc, LLMTruncatedError) and max_output_tokens < model.max_output_tokens:
                raise TokenBudgetExceeded(f"token budget of {self._limit} cut the answer off") from exc
            raise
        self._record(model.name, response.model, response.usage, started)
        return response

    def _record(
        self, requested: str, served: str | None, usage: Usage, started: float, error: str | None = None
    ) -> None:
        self.spent += usage.total
        self._sink.record(
            UsageRecord(
                run_id=self._run_id,
                node=self._node,
                model_requested=requested,
                model_served=served,
                usage=usage,
                latency_ms=round((self._clock() - started) * 1000),
                status=LLMCallStatus.SUCCEEDED if error is None else LLMCallStatus.FAILED,
                error=error,
            )
        )


def estimate_tokens(messages: Sequence[Message], tools: Sequence[ToolDefinition]) -> int:
    """Rough prompt size. Real usage is recorded after the call; this only decides whether to make it."""
    chars = sum(len(item.model_dump_json(exclude_none=True)) for item in (*messages, *tools))
    return chars // _CHARS_PER_TOKEN + 1
