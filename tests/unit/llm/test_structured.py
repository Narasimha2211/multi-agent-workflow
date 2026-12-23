from __future__ import annotations

import pytest

from maw.llm.base import LLMResponse, Message
from maw.llm.metering import ModelHandle, TokenMeter
from maw.llm.structured import StructuredOutputError, request_structured
from maw.schemas.base import LLMModel
from tests.fakes import FakeUsageSink, ScriptedLLM, calls_tool, says


class Answer(LLMModel):
    value: int


def ask(llm: ScriptedLLM) -> Answer:
    def check(answer: Answer) -> None:
        if answer.value > 100:
            raise ValueError("value is too big")

    meter = TokenMeter(run_id="r", node="n", used=0, limit=100_000, sink=FakeUsageSink())
    return request_structured(
        meter,
        ModelHandle(llm, "m"),
        [Message(role="user", content="?")],
        schema=Answer,
        tool_name="submit",
        description="Submit it.",
        check=check,
    )


GOOD = calls_tool("submit", {"value": 1})


def test_valid_answer_needs_one_call() -> None:
    llm = ScriptedLLM([GOOD])
    assert ask(llm) == Answer(value=1)
    assert llm.requests[0].require_tool == "submit"


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        (calls_tool("submit", {"value": "1"}), "value: Input should be a valid integer"),
        (calls_tool("submit", "{oops"), "Invalid JSON"),
        (calls_tool("submit", {"value": 101}), "value is too big"),
        (says("The answer is 1"), "expected exactly one call to submit"),
    ],
)
def test_invalid_answer_is_repaired_once(bad: LLMResponse, problem: str) -> None:
    llm = ScriptedLLM([bad, GOOD])
    assert ask(llm) == Answer(value=1)
    first, second = llm.requests
    assert second.messages[: len(first.messages)] == first.messages  # append-only
    assert second.messages[len(first.messages)] == bad.message
    assert problem in second.messages[-1].content
    assert second.messages[-1].role == ("tool" if bad.message.tool_calls else "user")


def test_gives_up_after_the_repair() -> None:
    llm = ScriptedLLM([says("no"), says("still no"), GOOD])
    with pytest.raises(StructuredOutputError, match="after 2 attempts") as error:
        ask(llm)
    assert not error.value.retryable
    assert len(llm.requests) == 2
