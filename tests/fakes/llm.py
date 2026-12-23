"""An LLM that replays a script."""

from __future__ import annotations

import json
from collections.abc import Iterable

from pydantic import BaseModel, JsonValue

from maw.llm.base import LLMRequest, LLMResponse, Message, ToolCall, Usage

DEFAULT_USAGE = Usage(input_tokens=10, output_tokens=5)


class ScriptError(AssertionError):
    """The code under test and the script disagree."""


def says(content: str, *, usage: Usage = DEFAULT_USAGE) -> LLMResponse:
    """A plain text answer."""
    return LLMResponse(message=Message(role="assistant", content=content), usage=usage, model="scripted")


def calls_tool(
    name: str,
    arguments: BaseModel | dict[str, JsonValue] | str,
    *,
    call_id: str = "call_1",
    usage: Usage = DEFAULT_USAGE,
) -> LLMResponse:
    """A tool call. Pass a string to script malformed arguments."""
    if isinstance(arguments, BaseModel):
        arguments = arguments.model_dump_json()
    elif isinstance(arguments, dict):
        arguments = json.dumps(arguments)
    call = ToolCall(id=call_id, name=name, arguments_json=arguments)
    return LLMResponse(message=Message(role="assistant", tool_calls=(call,)), usage=usage, model="scripted")


class ScriptedLLM:
    """Implements ``LLMClient``. Returns (or raises) each step in order and records every request.

    A tool call must name a tool the request offered. A ``says`` reply to a ``require_tool`` request is
    allowed, because models that reject forced tool choice can really do that.
    """

    def __init__(self, steps: Iterable[LLMResponse | Exception]) -> None:
        self._steps = list(steps)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        index = len(self.requests)
        self.requests.append(request)
        if index >= len(self._steps):
            raise ScriptError(f"unexpected LLM call #{index + 1}: the script has {len(self._steps)} steps")
        step = self._steps[index]
        if isinstance(step, Exception):
            raise step
        offered = {tool.name for tool in request.tools}
        for call in step.message.tool_calls:
            if call.name not in offered:
                raise ScriptError(
                    f"step {index + 1} calls '{call.name}', but offered tools: {sorted(offered)}"
                )
        return step

    def assert_finished(self) -> None:
        if len(self.requests) < len(self._steps):
            raise ScriptError(f"only {len(self.requests)} of {len(self._steps)} scripted steps were used")
