"""Anthropic Messages API adapter."""

from __future__ import annotations

import json
from typing import Any, cast

import anthropic
from anthropic.types import Message as AnthropicMessage
from pydantic import JsonValue

from maw.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMTruncatedError,
    Message,
    ToolCall,
    ToolDefinition,
    Usage,
)
from maw.llm.capabilities import supports_forced_tool_choice
from maw.llm.openai_client import required_tool_instruction

PROVIDER = "anthropic"


class AnthropicClient:
    """Implements ``LLMClient``."""

    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = build_payload(request)
        try:
            message = cast(AnthropicMessage, self._client.messages.create(**payload))
        except anthropic.APIStatusError as exc:
            retryable = exc.status_code in (408, 409, 429) or exc.status_code >= 500
            raise LLMError(
                f"Anthropic API returned {exc.status_code}: {exc.message}", retryable=retryable
            ) from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise LLMError(f"could not reach the Anthropic API: {exc}", retryable=True) from exc
        return parse_response(message)


def build_payload(request: LLMRequest) -> dict[str, Any]:
    # No sampling parameters: current Claude models reject them.
    system = [message.content for message in request.messages if message.role == "system"]
    payload: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_output_tokens,
        "messages": _messages(request.messages),
    }
    if request.tools:
        payload["tools"] = [_tool(tool) for tool in request.tools]
        if not request.allow_tool_calls:
            payload["tool_choice"] = {"type": "none"}
        elif request.require_tool is not None and supports_forced_tool_choice(request.model):
            payload["tool_choice"] = {
                "type": "tool",
                "name": request.require_tool,
                "disable_parallel_tool_use": True,
            }
        else:
            payload["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
            if request.require_tool is not None:
                # In the system prompt, so it stays identical when a repair turn is appended.
                system.append(required_tool_instruction(request.require_tool))
    if system:
        payload["system"] = "\n\n".join(system)
    return payload


def parse_response(response: AnthropicMessage) -> LLMResponse:
    raw = response.usage
    usage = Usage(
        input_tokens=raw.input_tokens
        + (raw.cache_creation_input_tokens or 0)
        + (raw.cache_read_input_tokens or 0),
        output_tokens=raw.output_tokens,
    )
    match response.stop_reason:
        case "end_turn" | "stop_sequence" | "tool_use":
            pass
        case "max_tokens":
            raise LLMTruncatedError(usage)
        case "schema_enforcement_failed":
            raise LLMError("the model's tool call did not match its schema", retryable=True, usage=usage)
        case reason:
            raise LLMError(f"the model stopped early: {reason}", retryable=False, usage=usage)
    calls = tuple(
        ToolCall(id=block.id, name=block.name, arguments_json=json.dumps(block.input))
        for block in response.content
        if block.type == "tool_use"
    )
    message = Message(
        role="assistant",
        content="".join(block.text for block in response.content if block.type == "text"),
        tool_calls=calls,
        provider_content={PROVIDER: cast(JsonValue, response.to_dict(mode="json")["content"])},
    )
    return LLMResponse(message=message, usage=usage, model=response.model)


def _messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        role = "assistant" if message.role == "assistant" else "user"
        blocks = _blocks(message)
        if out and out[-1]["role"] == role:  # tool results and a following user message share one turn
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    return out


def _blocks(message: Message) -> list[Any]:
    if message.role == "tool":
        return [{"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}]
    if message.provider_content is not None and PROVIDER in message.provider_content:
        return list(cast(list[JsonValue], message.provider_content[PROVIDER]))
    blocks: list[Any] = [{"type": "text", "text": message.content}] if message.content else []
    blocks += [
        {"type": "tool_use", "id": call.id, "name": call.name, "input": json.loads(call.arguments_json)}
        for call in message.tool_calls
    ]
    return blocks


def _tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "strict": True,
        # Moves constraints that strict mode does not support, such as maxItems, into descriptions.
        "input_schema": anthropic.transform_schema(cast(dict[str, Any], tool.parameters)),
    }
