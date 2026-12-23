"""Adapters through the real SDKs, with a fake HTTP transport."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion
from pydantic import JsonValue, SecretStr

from maw.llm import anthropic_client, openai_client
from maw.llm.anthropic_client import AnthropicClient
from maw.llm.base import LLMClient, LLMError, LLMRequest, LLMTruncatedError, Message, ToolCall, ToolDefinition
from maw.llm.factory import ConfigurationError, create_model
from maw.llm.openai_client import OpenAIClient
from maw.schemas.memory import MemoryExtraction
from maw.schemas.plan import Plan
from maw.schemas.review import Review
from maw.settings import Settings
from maw.tools.builtin import create_registry

TOOL = ToolDefinition(name="submit_plan", description="Submit.", parameters=Plan.model_json_schema())


def make_request(model: str, *messages: Message, **options: Any) -> LLMRequest:
    default = (Message(role="system", content="Rules"), Message(role="user", content="Hi"))
    fields: dict[str, Any] = {"tools": (TOOL,), "max_output_tokens": 500} | options
    return LLMRequest(model=model, messages=messages or default, **fields)


# --- tool choice ---


def test_anthropic_forces_the_tool_only_where_the_model_allows_it() -> None:
    old = anthropic_client.build_payload(make_request("claude-sonnet-5", require_tool="submit_plan"))
    assert old["tool_choice"]["type"] == "tool"
    assert old["system"] == "Rules"
    new = anthropic_client.build_payload(make_request("claude-sonnet-5-6", require_tool="submit_plan"))
    assert new["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert "must respond by calling the `submit_plan` tool" in new["system"]
    assert new["tools"][0]["strict"] is True
    assert not {"temperature", "top_p", "top_k"} & set(new)


def test_openai_forces_the_tool_except_for_claude_aliases_behind_a_gateway() -> None:
    gpt = openai_client.build_payload(make_request("gpt-4o", require_tool="submit_plan"))
    assert gpt["tool_choice"]["function"]["name"] == "submit_plan"
    alias = openai_client.build_payload(make_request("claude-sonnet", require_tool="submit_plan"))
    assert alias["tool_choice"] == "auto"
    assert "submit_plan" in alias["messages"][0]["content"]
    assert "response_format" not in gpt | alias


def test_forbidding_calls_keeps_the_tools() -> None:
    request = make_request("claude-sonnet-5-6", allow_tool_calls=False)
    payload = anthropic_client.build_payload(request)
    assert payload["tool_choice"] == {"type": "none"}
    assert payload["tools"]
    assert openai_client.build_payload(request)["tool_choice"] == "none"


# --- schemas ---


def objects(node: Any) -> list[dict[str, Any]]:
    if isinstance(node, list):
        return [found for item in node for found in objects(item)]
    if not isinstance(node, dict):
        return []
    here = [node] if node.get("type") == "object" else []
    return here + [found for item in node.values() for found in objects(item)]


def all_schemas() -> list[dict[str, Any]]:
    tools = create_registry(Settings(tavily_api_key=SecretStr("k"))).definitions()
    return [t.parameters for t in tools] + [m.model_json_schema() for m in (Plan, Review, MemoryExtraction)]


@pytest.mark.parametrize("schema", all_schemas())
def test_every_schema_fits_the_strict_subset_of_both_providers(schema: dict[str, Any]) -> None:
    strict = openai_client.strict_schema(schema)
    for item in objects(strict):
        assert item["additionalProperties"] is False
        assert item["required"] == list(item["properties"])
    assert not {'"$ref"', '"$defs"', '"default"'} & set(json.dumps(strict).replace(":", " ").split())
    claude = anthropic.transform_schema(schema)
    for item in objects(claude):
        assert item["additionalProperties"] is False
        assert item["properties"], "Claude could only return {} for an object with no listed keys"
    keywords = json.dumps(claude)
    assert not [k for k in ("oneOf", "minimum", "maximum", "maxItems") if f'"{k}":' in keywords]


# --- conversations ---


def test_anthropic_sends_thinking_blocks_back_unchanged_and_merges_results() -> None:
    blocks: list[JsonValue] = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "c1", "name": "t", "input": {}},
    ]
    call = ToolCall(id="c1", name="t", arguments_json="{}")
    payload = anthropic_client.build_payload(
        make_request(
            "claude-sonnet-5-6",
            Message(role="user", content="Hi"),
            Message(role="assistant", tool_calls=(call,), provider_content={"anthropic": blocks}),
            Message(role="tool", tool_call_id="c1", content="Result"),
            Message(role="user", content="Go on"),
        )
    )
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    assert payload["messages"][1]["content"] == blocks
    assert [b["type"] for b in payload["messages"][2]["content"]] == ["tool_result", "text"]


@pytest.mark.parametrize(("completion_tokens", "total"), [(318, 2187), (2174, 2187)])
def test_openai_usage_includes_thinking_tokens(completion_tokens: int, total: int) -> None:
    """Gemini leaves them out of ``completion_tokens``; OpenAI does not."""
    completion = ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "17"}}
            ],
            "usage": {"prompt_tokens": 13, "completion_tokens": completion_tokens, "total_tokens": total},
        }
    )
    usage = openai_client.parse_response(completion).usage
    assert (usage.input_tokens, usage.output_tokens) == (13, 2174)


def test_openai_sends_gemini_signatures_back_unchanged() -> None:
    signature = {"google": {"thought_signature": "sig=="}}
    function = {"name": "t", "arguments": "{}"}
    calls = [
        {"id": "c1", "type": "function", "function": function, "extra_content": signature},
        {"id": "c2", "type": "function", "function": function},
    ]
    completion = ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "gemini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": calls},
                }
            ],
        }
    )
    message = openai_client.parse_response(completion).message
    stored = Message.model_validate_json(message.model_dump_json())  # what a checkpoint does
    payload = openai_client.build_payload(make_request("gemini", stored))
    assert payload["messages"][0]["tool_calls"] == calls


def test_openai_conversation_format() -> None:
    call = ToolCall(id="c1", name="t", arguments_json='{"a":1}')
    messages = openai_client.build_payload(
        make_request(
            "gpt-4o",
            Message(role="assistant", tool_calls=(call,)),
            Message(role="tool", tool_call_id="c1", content="Result"),
        )
    )["messages"]
    function = {"name": "t", "arguments": '{"a":1}'}
    assert messages == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": function}],
        },
        {"role": "tool", "content": "Result", "tool_call_id": "c1"},
    ]


# --- responses ---


def anthropic_reply(stop_reason: str = "tool_use") -> dict[str, Any]:
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Calling"},
            {"type": "tool_use", "id": "c1", "name": "submit_plan", "input": {"a": 1}},
        ],
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
    }


def openai_reply(finish_reason: str = "tool_calls") -> dict[str, Any]:
    function = {"name": "submit_plan", "arguments": '{"a": 1}'}
    message = {
        "role": "assistant",
        "content": "Calling",
        "refusal": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": function}],
    }
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "claude-sonnet-5-6",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message, "logprobs": None}],
        "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22},
    }


def client_for(provider: str, status: int, body: dict[str, Any]) -> LLMClient:
    transport = httpx2.MockTransport(lambda _: httpx2.Response(status, json=body))
    http = httpx2.Client(transport=transport)
    if provider == "openai":
        return OpenAIClient(openai.OpenAI(api_key="k", max_retries=0, http_client=http))
    return AnthropicClient(anthropic.Anthropic(api_key="k", max_retries=0, http_client=http))


REPLIES = {"openai": openai_reply, "anthropic": anthropic_reply}


@pytest.mark.parametrize("provider", REPLIES)
def test_response_is_normalized(provider: str) -> None:
    response = client_for(provider, 200, REPLIES[provider]()).complete(make_request("gpt-4o"))
    assert response.message.content == "Calling"
    assert response.message.tool_calls == (ToolCall(id="c1", name="submit_plan", arguments_json='{"a": 1}'),)
    assert (response.usage.input_tokens, response.usage.output_tokens) == (15, 7)
    assert response.model == "claude-sonnet-5-6"
    if provider == "anthropic":
        assert response.message.provider_content == {"anthropic": anthropic_reply()["content"]}


@pytest.mark.parametrize(("provider", "reason"), [("openai", "length"), ("anthropic", "max_tokens")])
def test_truncated_answers_are_errors_that_still_cost_tokens(provider: str, reason: str) -> None:
    with pytest.raises(LLMTruncatedError) as error:
        client_for(provider, 200, REPLIES[provider](reason)).complete(make_request("gpt-4o"))
    assert error.value.usage.total == 22


@pytest.mark.parametrize(
    ("provider", "reason", "retryable"),
    [
        ("openai", "content_filter", False),
        ("anthropic", "refusal", False),
        ("anthropic", "schema_enforcement_failed", True),
    ],
)
def test_other_early_stops_are_errors(provider: str, reason: str, retryable: bool) -> None:
    with pytest.raises(LLMError) as error:
        client_for(provider, 200, REPLIES[provider](reason)).complete(make_request("gpt-4o"))
    assert error.value.retryable is retryable


@pytest.mark.parametrize("provider", REPLIES)
@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (401, False), (402, False), (429, True), (500, True), (529, True)]
)
def test_http_errors(provider: str, status: int, retryable: bool) -> None:
    with pytest.raises(LLMError, match=str(status)) as error:
        client_for(provider, status, {"error": {"message": "no"}}).complete(make_request("gpt-4o"))
    assert error.value.retryable is retryable


def test_exhausted_openai_quota_is_not_retryable() -> None:
    body = {"error": {"message": "no", "code": "insufficient_quota"}}
    with pytest.raises(LLMError) as error:
        client_for("openai", 429, body).complete(make_request("gpt-4o"))
    assert not error.value.retryable


# --- factory ---


def test_factory_routes_openai_models_through_the_gateway() -> None:
    settings = Settings(
        openai_api_key=SecretStr("sk-gw-x"),
        openai_base_url="http://localhost:8000/v1",
        worker_model="openai:claude-sonnet",
    )
    model = create_model(settings, "worker")
    assert model.name == "claude-sonnet"
    assert isinstance(model.client, OpenAIClient)
    sdk = model.client._client
    assert (str(sdk.base_url), sdk.max_retries) == ("http://localhost:8000/v1/", 1)


def test_factory_builds_anthropic_models_and_needs_a_key() -> None:
    assert isinstance(
        create_model(Settings(anthropic_api_key=SecretStr("k")), "planner").client, AnthropicClient
    )
    for ref, name in (("openai:gpt-4o", "OPENAI_API_KEY"), ("anthropic:claude-x", "ANTHROPIC_API_KEY")):
        with pytest.raises(ConfigurationError, match=name):
            create_model(Settings(reviewer_model=ref), "reviewer")
