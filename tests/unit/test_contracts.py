"""LLM and tool contracts, and the fakes that implement them."""

from __future__ import annotations

import math
import socket

import pytest
from pydantic import ValidationError

from maw.llm.base import LLMClient, LLMError, LLMRequest, Message
from maw.memory.embeddings import Embeddings
from maw.schemas.enums import RiskLevel
from maw.tools.base import Tool, ToolContext, ToolError
from tests.fakes import (
    FakeEmbeddings,
    FakeInput,
    FakeOutput,
    FakeTool,
    ScriptedLLM,
    ScriptError,
    calls_tool,
    says,
)

CONTEXT = ToolContext(run_id="r", workspace_id="w", execution_id="e")


def request(*tools: Tool, require_tool: str | None = None) -> LLMRequest:
    return LLMRequest(
        model="test",
        messages=(Message(role="user", content="Hi"),),
        tools=tuple(tool.spec.definition() for tool in tools),
        require_tool=require_tool,
        max_output_tokens=100,
    )


# --- contracts ---


def test_model_never_sees_tool_risk() -> None:
    definition = FakeTool(risk=RiskLevel.RISKY).spec.definition()
    assert "risk" not in definition.model_dump_json()


def test_risky_tools_cannot_retry() -> None:
    FakeTool(risk=RiskLevel.SAFE, max_attempts=3)
    with pytest.raises(ValueError, match="must not retry"):
        FakeTool(risk=RiskLevel.RISKY, max_attempts=2)


def test_required_tool_must_be_offered() -> None:
    with pytest.raises(ValidationError, match="not in tools"):
        request(require_tool="submit_plan")


def test_message_fields_must_match_the_role() -> None:
    for fields in (
        {"role": "tool"},
        {"role": "user", "tool_call_id": "c1"},
        {"role": "user", "provider_content": {}},
    ):
        with pytest.raises(ValidationError):
            Message.model_validate(fields)


# --- ScriptedLLM ---


def test_scripted_llm_replays_steps_and_records_requests() -> None:
    tool = FakeTool()
    llm = ScriptedLLM(
        [calls_tool("fake_tool", FakeInput(query="x")), LLMError("busy", retryable=True), says("Done")]
    )
    client: LLMClient = llm

    call = client.complete(request(tool)).message.tool_calls[0]
    assert FakeInput.model_validate_json(call.arguments_json) == FakeInput(query="x")
    with pytest.raises(LLMError, match="busy"):
        client.complete(request())
    with pytest.raises(ScriptError, match="only 2 of 3"):
        llm.assert_finished()
    assert client.complete(request()).message.content == "Done"
    llm.assert_finished()
    assert [len(r.tools) for r in llm.requests] == [1, 0, 0]


def test_scripted_llm_rejects_extra_calls_and_unoffered_tools() -> None:
    with pytest.raises(ScriptError, match="unexpected LLM call #1"):
        ScriptedLLM([]).complete(request())
    with pytest.raises(ScriptError, match="offered tools"):
        ScriptedLLM([calls_tool("other", {})]).complete(request(FakeTool()))


# --- FakeTool ---


def test_fake_tool_replays_results_then_echoes() -> None:
    fake = FakeTool(results=[ToolError("flaky", retryable=True), FakeOutput(result="ok")])
    tool: Tool = fake
    args = FakeInput(query="q")
    with pytest.raises(ToolError, match="flaky"):
        tool.run(args, CONTEXT)
    assert tool.run(args, CONTEXT) == FakeOutput(result="ok")
    assert tool.run(args, CONTEXT) == FakeOutput(result="fake_tool: q")
    assert fake.calls == [args] * 3


# --- FakeEmbeddings ---


def test_fake_embeddings_are_stable_normalized_and_rank_shared_words() -> None:
    embeddings: Embeddings = FakeEmbeddings()
    query, near, far, empty = embeddings.embed(
        ["postgres stores checkpoints", "checkpoints live in Postgres", "bananas are yellow", ""]
    )

    def similarity(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert embeddings.embed(["postgres stores checkpoints"]) == [query]
    assert similarity(query, near) > similarity(query, far)
    assert all(math.isclose(similarity(v, v), 1.0) for v in (query, near, far, empty))
    assert len(query) == embeddings.dimension


def test_fake_embeddings_do_not_depend_on_the_process() -> None:
    vector = FakeEmbeddings(dimension=8).embed(["postgres"])[0]
    assert vector.index(1.0) == 1  # SHA-256, unlike hash(), is not seeded per process


# --- offline guard ---


def test_network_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="must not open network"):
        socket.create_connection(("127.0.0.1", 9))
