"""Workflow state.

Everything here is checkpointed, so it holds only plain JSON. Pydantic models do not survive LangGraph's
serializer: nested strict models come back as dicts without an error. Nodes parse with ``load`` and store with
``dump``.
"""

from __future__ import annotations

import json
import operator
from enum import StrEnum
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel

from maw.jsontext import clean_text
from maw.llm.base import Message
from maw.schemas.enums import RiskLevel
from maw.schemas.limits import RunLimits
from maw.schemas.plan import Plan, Task

# Raise when a change to the state or topology means older paused runs cannot resume.
GRAPH_VERSION = 1

type Json = dict[str, Any]
type Update = dict[str, Any]


class TaskResult(TypedDict):
    output: str
    revisions: int
    approved_by: str  # "reviewer" or "human"


class PendingTool(TypedDict):
    """A validated tool call that has not finished."""

    execution_id: str  # unique in the run; provider call IDs may repeat
    call_id: str  # the provider's ID, needed to answer the call
    name: str
    args: Json
    risk: RiskLevel  # a copy for display and pausing; tool_exec checks the registry again
    outcome_unknown: bool


class ToolGrant(TypedDict):
    """A human's approval of one exact call."""

    execution_id: str
    approval_id: str
    args_hash: str | None


def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**left, **right}


class State(TypedDict):
    # --- fixed at submission ---
    run_id: str
    workspace_id: str
    goal: str
    limits: Json
    confidence_threshold: float

    # --- plan and results ---
    memories: list[Json]
    plan: Json | None
    results: Annotated[dict[str, TaskResult], merge]

    # --- current task; reset by the supervisor ---
    task_id: str | None
    # Append-only within a task. Claude rejects a conversation whose earlier turns changed.
    messages: Annotated[list[Json], operator.add]
    draft: str
    review: Json | None
    approved_by: str
    revisions: int
    tool_calls: int
    pending_tool: PendingTool | None
    grant: ToolGrant | None
    # The last node's choice of branch, read by ``routing``.
    decision: str | None

    # --- totals for the run ---
    step_count: Annotated[int, operator.add]
    tokens_used: Annotated[int, operator.add]
    active_seconds: Annotated[float, operator.add]
    human_revisions: Annotated[int, operator.add]
    executions: Annotated[int, operator.add]

    # --- outcome; set once, and ends the run ---
    outcome: str | None
    error: str | None
    final_output: str | None


def initial_state(
    *, run_id: str, workspace_id: str, goal: str, limits: RunLimits, confidence_threshold: float
) -> State:
    return State(
        run_id=run_id,
        workspace_id=workspace_id,
        goal=goal,
        limits=dump(limits),
        confidence_threshold=confidence_threshold,
        memories=[],
        plan=None,
        results={},
        task_id=None,
        messages=[],
        draft="",
        review=None,
        approved_by="",
        revisions=0,
        tool_calls=0,
        pending_tool=None,
        grant=None,
        decision=None,
        step_count=0,
        tokens_used=0,
        active_seconds=0.0,
        human_revisions=0,
        executions=0,
        outcome=None,
        error=None,
        final_output=None,
    )


def dump(model: BaseModel) -> Json:
    return model.model_dump(mode="json")


def to_plain(update: Update) -> Update:
    """Turn enum members into strings, which is all a checkpoint may hold, and drop text Postgres rejects."""

    def convert(value: Any) -> Any:
        if isinstance(value, StrEnum):
            return value.value
        if isinstance(value, str):
            return clean_text(value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return {key: convert(value) for key, value in update.items()}


def load[T: BaseModel](schema: type[T], data: Json | None) -> T:
    """Parse JSON from state. Goes through text because strict models only accept lists as tuples there."""
    if data is None:
        raise RuntimeError(f"state has no {schema.__name__} yet")
    return schema.model_validate_json(json.dumps(data))


def run_limits(state: State) -> RunLimits:
    return load(RunLimits, state["limits"])


def plan_of(state: State) -> Plan:
    return load(Plan, state["plan"])


def current_task(state: State) -> Task:
    return next(task for task in plan_of(state).tasks if task.id == state["task_id"])


def conversation(state: State) -> list[Message]:
    return [load(Message, message) for message in state["messages"]]


def pending_tool(state: State) -> PendingTool:
    if (pending := state["pending_tool"]) is None:
        raise RuntimeError("state has no pending tool")
    return pending
