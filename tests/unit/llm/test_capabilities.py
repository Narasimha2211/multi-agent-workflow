from __future__ import annotations

import pytest

from maw.llm.capabilities import supports_forced_tool_choice


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-5-6", False),
        ("claude-opus-5-5", False),
        ("claude-fable-5-1", False),
        ("claude-opus-6", False),
        ("claude-sonnet-5", True),
        ("claude-opus-4-8", True),
        ("claude-fable-5", True),
        ("claude-haiku-5-5", True),
        ("claude-haiku-4-5-20251001", True),
        ("claude-sonnet", False),  # llm-gateway alias: could be any version
        ("claude-newline-1-0", False),
        ("gpt-4o", True),
    ],
)
def test_supports_forced_tool_choice(model: str, expected: bool) -> None:
    assert supports_forced_tool_choice(model) is expected
