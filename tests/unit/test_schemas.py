from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from maw.hashing import json_sha256
from maw.schemas.api import WorkflowCreate
from maw.schemas.approval import (
    ApprovalPayload,
    ReviewApproval,
    ToolCallApproval,
    UnknownOutcomeApproval,
)
from maw.schemas.enums import RunStatus
from maw.schemas.events import PlanCreated, RunEvent
from maw.schemas.limits import RunLimitOverrides, RunLimits
from maw.schemas.plan import MAX_TASKS, Plan, Task
from maw.schemas.review import Review


def task(task_id: str, *depends_on: str, **changes: Any) -> dict[str, Any]:
    return {
        "id": task_id,
        "objective": "Do it",
        "worker": "research",
        "depends_on": list(depends_on),
        "acceptance_criteria": ["Cites a source", "Is under 200 words"],
    } | changes


def parse_plan(*tasks: dict[str, Any], **extra: Any) -> Plan:
    return Plan.model_validate_json(json.dumps({"summary": "Approach", "tasks": tasks} | extra))


def parse_review(*verdicts: tuple[int, bool], confidence: Any = 0.9) -> Review:
    criteria = [{"criterion": n, "passed": passed, "evidence": "Seen"} for n, passed in verdicts]
    return Review.model_validate_json(
        json.dumps({"criteria": criteria, "confidence": confidence, "feedback": "Fine"})
    )


# --- plan ---


def test_plan_orders_dependencies_first() -> None:
    plan = parse_plan(task("write", "find", "check"), task("check", "find"), task("find"))
    assert plan.execution_order() == ("find", "check", "write")


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        ([task("a"), task("a")], "unique"),
        ([task("a", "ghost")], "unknown tasks"),
        ([task("a", "a")], "cycle"),
        ([task("a", "b"), task("b", "a")], "cycle"),
        ([], "at least 1"),
        ([task(f"t{i}") for i in range(MAX_TASKS + 1)], "at most"),
        ([task("a", worker="hacker")], "worker"),
        ([task("a", acceptance_criteria=[])], "acceptance_criteria"),
        ([task("a", objective="   ")], "objective"),
        ([task("Bad ID")], "pattern"),
        ([task("a", risk="safe")], "Extra inputs"),
    ],
)
def test_plan_rejects_invalid_tasks(tasks: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        parse_plan(*tasks)


# --- review ---


def test_review_passes_only_if_every_criterion_does() -> None:
    assert parse_review((1, True), (2, True)).all_passed
    assert not parse_review((1, True), (2, False)).all_passed


@pytest.mark.parametrize("confidence", ["0.9", 1.1, -0.1, None])
def test_review_does_not_coerce_or_clamp_confidence(confidence: Any) -> None:
    with pytest.raises(ValidationError):
        parse_review((1, True), confidence=confidence)


def test_review_must_assess_every_criterion_once() -> None:
    subject = Task.model_validate_json(json.dumps(task("a")))
    parse_review((2, True), (1, True)).check_covers(subject)
    for verdicts in ([(1, True)], [(1, True), (1, True)], [(1, True), (2, True), (3, True)]):
        with pytest.raises(ValueError, match="exactly once"):
            parse_review(*verdicts).check_covers(subject)


# --- approval ---


def test_tool_approval_covers_only_the_exact_call() -> None:
    approval = ToolCallApproval.for_call(
        task_id="send", tool_call_id="c1", tool_name="http_post", args={"url": "https://a.test", "n": 1}
    )
    same: dict[str, JsonValue] = {"n": 1, "url": "https://a.test"}  # key order is irrelevant
    assert approval.covers(tool_call_id="c1", tool_name="http_post", args=same)
    assert not approval.covers(tool_call_id="c1", tool_name="http_post", args=same | {"n": 2})
    assert not approval.covers(tool_call_id="c2", tool_name="http_post", args=same)
    assert not approval.covers(tool_call_id="c1", tool_name="write_file", args=same)


def test_approval_payloads_round_trip_with_distinct_dedupe_keys() -> None:
    call: dict[str, Any] = {"task_id": "a", "tool_call_id": "c1", "tool_name": "http_post", "args": {}}
    payloads: list[ApprovalPayload] = [
        ToolCallApproval.for_call(**call),
        UnknownOutcomeApproval.for_call(**call),
        ReviewApproval(task_id="a", revision=0, output="Draft", review=parse_review((1, False))),
        ReviewApproval(task_id="a", revision=1, output="Draft", review=parse_review((1, False))),
    ]
    adapter: TypeAdapter[ApprovalPayload] = TypeAdapter(ApprovalPayload)
    assert [adapter.validate_json(p.model_dump_json()) for p in payloads] == payloads
    assert len({p.dedupe_key for p in payloads}) == len(payloads)


def test_json_hash_rejects_nan() -> None:
    with pytest.raises(ValueError, match="JSON compliant"):
        json_sha256(float("nan"))


# --- events, limits, API ---


def test_event_round_trips_through_json() -> None:
    event = RunEvent(
        run_id=uuid4(),
        seq=1,
        node="planner",
        created_at=datetime.now(UTC),
        data=PlanCreated(plan=parse_plan(task("a"))),
    )
    assert RunEvent.model_validate_json(event.model_dump_json()) == event


def test_limit_overrides_can_only_tighten() -> None:
    limits = RunLimits().tightened_by(
        RunLimitOverrides(max_steps=5, max_tokens=2_000_000, max_revisions_per_task=0)
    )
    assert (limits.max_steps, limits.max_tokens, limits.max_revisions_per_task) == (5, 100_000, 0)
    assert limits.max_tool_calls_per_task == RunLimits().max_tool_calls_per_task
    assert RunLimits().tightened_by(None) == RunLimits()


def test_workflow_create_validates_input() -> None:
    assert WorkflowCreate(goal="  Compare databases ").goal == "Compare databases"
    for body in (
        {"goal": " "},
        {"goal": "x", "status": "succeeded"},
        {"goal": "x", "limits": {"max_steps": 0}},
    ):
        with pytest.raises(ValidationError):
            WorkflowCreate.model_validate(body)


def test_terminal_statuses() -> None:
    active = {s for s in RunStatus if not s.is_terminal}
    assert active == {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_APPROVAL}
