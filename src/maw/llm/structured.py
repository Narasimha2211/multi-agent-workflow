"""Structured output through a tool call, validated, with one chance to repair."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic import BaseModel, JsonValue, ValidationError

from maw.llm.base import LLMError, Message, ToolDefinition
from maw.llm.metering import ModelHandle, TokenMeter

MAX_ATTEMPTS = 2


class StructuredOutputError(LLMError):
    """The model did not produce a valid answer, even after being told what was wrong."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


def request_structured[T: BaseModel](
    meter: TokenMeter,
    model: ModelHandle,
    messages: Sequence[Message],
    *,
    schema: type[T],
    tool_name: str,
    description: str,
    check: Callable[[T], None] | None = None,
) -> T:
    """Ask for a ``schema``. ``check`` may raise ``ValueError`` for rules the schema cannot express."""
    parameters: dict[str, JsonValue] = schema.model_json_schema()
    tool = ToolDefinition(name=tool_name, description=description, parameters=parameters)
    conversation = list(messages)
    problem = ""
    for _ in range(MAX_ATTEMPTS):
        reply = meter.call(model, conversation, tools=(tool,), require_tool=tool_name).message
        try:
            if len(reply.tool_calls) != 1 or reply.tool_calls[0].name != tool_name:
                raise ValueError(f"expected exactly one call to {tool_name}")
            result = schema.model_validate_json(reply.tool_calls[0].arguments_json)
            if check is not None:
                check(result)
        except ValueError as exc:  # includes ValidationError
            problem = describe_error(exc)
        else:
            return result
        # Only append: Claude rejects a conversation whose earlier turns changed. Every call needs a result.
        correction = f"Invalid: {problem}\nCall {tool_name} once more with this fixed."
        conversation.append(reply)
        conversation += [
            Message(role="tool", tool_call_id=call.id, content=correction) for call in reply.tool_calls
        ] or [Message(role="user", content=correction)]
    raise StructuredOutputError(f"invalid {tool_name} after {MAX_ATTEMPTS} attempts: {problem}")


def describe_error(exc: ValueError) -> str:
    """A short description a model can act on."""
    if not isinstance(exc, ValidationError):
        return str(exc)
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in errors[:5])
