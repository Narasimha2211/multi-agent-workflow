from __future__ import annotations

from typing import Any

import pytest

from maw.graph import routing
from maw.graph.guards import exceeded
from maw.graph.routing import Decision, Node, judge
from maw.graph.state import State, initial_state
from maw.schemas.limits import RunLimits
from maw.schemas.review import CriterionResult, Review


def make_state(**changes: Any) -> State:
    state = initial_state(
        run_id="r", workspace_id="w", goal="g", limits=RunLimits(), confidence_threshold=0.75
    )
    return {**state, **changes}  # type: ignore[typeddict-item]


def review(passed: bool, confidence: float) -> Review:
    criterion = CriterionResult(criterion=1, passed=passed, evidence="e")
    return Review(criteria=(criterion,), confidence=confidence, feedback="f")


@pytest.mark.parametrize(
    ("passed", "confidence", "revisions", "expected"),
    [
        (True, 0.75, 0, Decision.APPROVE),  # the threshold itself is enough
        (True, 0.74, 0, Decision.ESCALATE),
        (False, 0.74, 0, Decision.ESCALATE),
        (False, 0.9, 0, Decision.REVISE),
        (False, 0.9, 1, Decision.REVISE),
        (False, 0.9, 2, Decision.ESCALATE),
        (True, 0.9, 2, Decision.APPROVE),
    ],
)
def test_judge(passed: bool, confidence: float, revisions: int, expected: Decision) -> None:
    assert judge(make_state(revisions=revisions), review(passed, confidence)) is expected


@pytest.mark.parametrize("name", [name for name in dir(routing) if name.startswith("after_")])
def test_an_outcome_always_leads_to_finalize(name: str) -> None:
    route = getattr(routing, name)
    expected = "__end__" if name == "after_finalize" else Node.FINALIZE
    for decision in (None, *Decision):
        assert route(make_state(outcome="limit_exceeded", decision=decision)) == expected


@pytest.mark.parametrize(
    ("counters", "reason"),
    [
        ({"step_count": 99, "tokens_used": 99_999, "active_seconds": 899.9}, None),
        ({"step_count": 100}, "step limit"),
        ({"tokens_used": 100_000}, "token limit"),
        ({"active_seconds": 900.0}, "active time"),
    ],
)
def test_exceeded(counters: dict[str, Any], reason: str | None) -> None:
    actual = exceeded(make_state(**counters))
    assert actual is None if reason is None else reason in (actual or "")
