"""Provider-neutral LLM contract. Adapters translate it to the OpenAI and Anthropic APIs."""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from maw.schemas.base import StrictModel, ToolName


class LLMError(Exception):
    """A model call failed. ``retryable`` is true for timeouts, rate limits, and server errors."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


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
    # Opaque provider blocks (e.g. Claude thinking blocks) that must be sent back unchanged.
    provider_content: JsonValue = None

    @model_validator(mode="after")
    def _check_role(self) -> Self:
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool_call_id is required for tool messages and invalid for others")
        if self.role != "assistant" and (self.tool_calls or self.provider_content is not None):
            raise ValueError("only assistant messages can have tool_calls or provider_content")
        return self


class Usage(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMRequest(StrictModel):
    model: str = Field(min_length=1)
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    # The response must call this tool. Adapters force it where the model allows and otherwise instruct the
    # model, so callers must still check the response.
    require_tool: ToolName | None = None
    max_output_tokens: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_required_tool(self) -> Self:
        if self.require_tool is not None and self.require_tool not in {tool.name for tool in self.tools}:
            raise ValueError(f"require_tool '{self.require_tool}' is not in tools")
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
