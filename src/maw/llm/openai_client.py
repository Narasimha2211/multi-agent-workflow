"""OpenAI Chat Completions adapter. Also used for llm-gateway and Gemini, which speak the same API."""

from __future__ import annotations

from typing import Any, cast

import openai
from openai.types.chat import ChatCompletion
from pydantic import JsonValue

from maw.llm.base import (
    NO_USAGE,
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

PROVIDER = "openai"


class OpenAIClient:
    """Implements ``LLMClient``."""

    def __init__(self, client: openai.OpenAI) -> None:
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = build_payload(request)
        try:
            completion = cast(ChatCompletion, self._client.chat.completions.create(**payload))
        except openai.APIStatusError as exc:
            quota = exc.code == "insufficient_quota"  # a 429 that waiting does not fix
            retryable = exc.status_code in (408, 409, 429) or exc.status_code >= 500
            raise LLMError(
                f"OpenAI API returned {exc.status_code}: {exc.message}", retryable=retryable and not quota
            ) from exc
        except openai.APIConnectionError as exc:  # includes timeouts
            raise LLMError(f"could not reach the OpenAI API: {exc}", retryable=True) from exc
        return parse_response(completion)


def build_payload(request: LLMRequest) -> dict[str, Any]:
    messages = [_message(message) for message in request.messages]
    payload: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
        "max_completion_tokens": request.max_output_tokens,
    }
    if not request.tools:
        return payload
    payload["tools"] = [_tool(tool) for tool in request.tools]
    payload["parallel_tool_calls"] = False
    if not request.allow_tool_calls:
        payload["tool_choice"] = "none"
    elif request.require_tool is None:
        payload["tool_choice"] = "auto"
    elif supports_forced_tool_choice(request.model):
        payload["tool_choice"] = {"type": "function", "function": {"name": request.require_tool}}
    else:
        payload["tool_choice"] = "auto"
        messages.insert(0, {"role": "system", "content": required_tool_instruction(request.require_tool)})
    return payload


def parse_response(completion: ChatCompletion) -> LLMResponse:
    usage = NO_USAGE
    if completion.usage is not None:
        reported = completion.usage
        # Gemini counts its thinking only in the total. OpenAI includes it in the completion tokens.
        output = max(reported.completion_tokens, reported.total_tokens - reported.prompt_tokens)
        usage = Usage(input_tokens=reported.prompt_tokens, output_tokens=output)
    if not completion.choices:
        raise LLMError("the OpenAI API returned no choices", retryable=True, usage=usage)
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise LLMTruncatedError(usage)
    if choice.finish_reason == "content_filter" or choice.message.refusal:
        raise LLMError("the model refused the request", retryable=False, usage=usage)
    calls = tuple(
        ToolCall(id=call.id, name=call.function.name, arguments_json=call.function.arguments)
        for call in choice.message.tool_calls or []
        if call.type == "function"
    )
    # Gemini signs its tool calls here, and rejects the next request if one does not come back unchanged.
    extras: dict[str, JsonValue] = {
        call.id: extra
        for call in choice.message.tool_calls or []
        if (extra := (call.model_extra or {}).get("extra_content"))
    }
    message = Message(
        role="assistant",
        content=choice.message.content or "",
        tool_calls=calls,
        provider_content={PROVIDER: extras} if extras else None,
    )
    return LLMResponse(message=message, usage=usage, model=completion.model)


def required_tool_instruction(name: str) -> str:
    """Used where the API cannot force the call."""
    return f"You must respond by calling the `{name}` tool exactly once. Do not answer in plain text."


def _message(message: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        out["content"] = message.content or None
        extras = cast(dict[str, JsonValue], (message.provider_content or {}).get(PROVIDER, {}))
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json}}
            | ({"extra_content": extras[c.id]} if c.id in extras else {})
            for c in message.tool_calls
        ]
    return out


def _tool(tool: ToolDefinition) -> dict[str, Any]:
    function = {
        "name": tool.name,
        "description": tool.description,
        "strict": True,
        "parameters": strict_schema(tool.parameters),
    }
    return {"type": "function", "function": function}


def strict_schema(schema: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Convert a Pydantic schema to OpenAI's strict subset.

    Every property is required and defaults are dropped, so the model always writes the value. References are
    inlined, because strict mode does not allow siblings such as ``description`` next to ``$ref``.
    """
    definitions = cast(dict[str, JsonValue], schema.get("$defs", {}))

    def convert(node: JsonValue) -> JsonValue:
        if isinstance(node, list):
            return [convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        if isinstance(ref := node.get("$ref"), str):
            target = cast(dict[str, JsonValue], definitions[ref.removeprefix("#/$defs/")])
            siblings = {key: value for key, value in node.items() if key != "$ref"}
            return convert({**target, **siblings})
        out: dict[str, JsonValue] = {}
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                # Property names are data: a property may itself be called "default" or "title".
                out[key] = {name: convert(prop) for name, prop in value.items()}
            elif key not in ("$defs", "default", "title"):
                out[key] = convert(value)
        if out.get("type") == "object":
            out.setdefault("properties", {})
            out["required"] = list(cast(dict[str, JsonValue], out["properties"]))
            out["additionalProperties"] = False
        return out

    return cast(dict[str, JsonValue], convert(schema))
