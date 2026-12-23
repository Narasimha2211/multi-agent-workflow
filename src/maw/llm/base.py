"""Provider-neutral LLM contract. Adapters translate it to the OpenAI and Anthropic APIs."""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from maw.schemas.base import StrictModel, ToolName


class Usage(StrictModel):
    input_tokens: int = Field(ge=0)  # includes cached input
    output_tokens: int = Field(ge=0)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


NO_USAGE = Usage(input_tokens=0, output_tokens=0)


class LLMError(Exception):
    """A model call failed. ``retryable`` is true for timeouts, rate limits, and server errors.

    ``usage`` is what the failed call still cost, such as a truncated answer.
    """

    def __init__(self, message: str, *, retryable: bool, usage: Usage = NO_USAGE) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.usage = usage


class LLMTruncatedError(LLMError):
    """The answer hit ``max_output_tokens``, so any tool call in it may be incomplete."""

    def __init__(self, usage: Usage) -> None:
        super().__init__("the model's answer was cut off at the output limit", retryable=False, usage=usage)


class ToolDefinition(StrictModel):
    """What the model sees of a tool."""

    name: ToolName
    description: str = Field(min_length=1)
    parameters: dict[str, JsonValue]


class ToolCall(StrictModel):
    id: str = Field(min_length=1)
    name: str
    arguments_json: str  # raw, so strict models can parse it with model_validate_json


class Message(StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    # Opaque blocks (e.g. Claude thinking blocks) keyed by provider. That adapter sends them back unchanged.
    provider_content: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def _check_role(self) -> Self:
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool_call_id is required for tool messages and invalid for others")
        if self.role != "assistant" and (self.tool_calls or self.provider_content is not None):
            raise ValueError("only assistant messages can have tool_calls or provider_content")
        return self


class LLMRequest(StrictModel):
    model: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    # The response must call this tool. Adapters force it where the model allows and otherwise instruct the
    # model, so callers must still check the response.
    require_tool: ToolName | None = None
    # False keeps the tools in the request but forbids calls. Dropping the tools instead would change the
    # conversation prefix, which current Claude models reject once thinking blocks are sent back.
    allow_tool_calls: bool = True
    max_output_tokens: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_required_tool(self) -> Self:
        if self.require_tool is not None and self.require_tool not in {tool.name for tool in self.tools}:
            raise ValueError(f"require_tool '{self.require_tool}' is not in tools")
        if self.require_tool is not None and not self.allow_tool_calls:
            raise ValueError("require_tool needs allow_tool_calls")
        return self


class LLMResponse(StrictModel):
    message: Message
    usage: Usage
    model: str  # the model that answered; a gateway may have fallen back to another one

    @model_validator(mode="after")
    def _check_role(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError("a response must be an assistant message")
        return self


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Make one model call. Raises ``LLMError``."""
        ...
