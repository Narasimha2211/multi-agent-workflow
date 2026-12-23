"""Every branch in the graph. Pure functions: state in, decision or next node out."""

from __future__ import annotations

from enum import StrEnum

from maw.graph.guards import can_revise
from maw.graph.state import State, current_task
from maw.schemas.enums import RunStatus, WorkerKind
from maw.schemas.review import Review


class Node(StrEnum):
    LOAD_MEMORY = "load_memory"
    PLANNER = "planner"
    SUPERVISOR = "supervisor"
    RESEARCH = "research"
    WRITER = "writer"
    TOOL_GATE = "tool_gate"
    TOOL_EXEC = "tool_exec"
    REVIEWER = "reviewer"
    HUMAN_REVIEW = "human_review"
    FINALIZE = "finalize"
    SAVE_MEMORY = "save_memory"


class Decision(StrEnum):
    # research
    CALL_TOOL = "call_tool"
    RETRY = "retry"  # the tool call was invalid; the model has been told why
    ANSWER = "answer"
    # tool_gate and tool_exec
    RUN_TOOL = "run_tool"
    CONTINUE = "continue"  # back to the worker with a tool result
    ASK_OUTCOME = "ask_outcome"
    # reviewer and human_review
    APPROVE = "approve"
    REVISE = "revise"
    ESCALATE = "escalate"


def judge(state: State, review: Review) -> Decision:
    """What to do with a review. First match wins; an unsure reviewer never approves or loops on its own."""
    if review.confidence < state["confidence_threshold"]:
        return Decision.ESCALATE
    if review.all_passed:
        return Decision.APPROVE
    return Decision.REVISE if can_revise(state) else Decision.ESCALATE


def after_load_memory(state: State) -> Node:
    return Node.FINALIZE if state["outcome"] else Node.PLANNER


def after_planner(state: State) -> Node:
    return Node.FINALIZE if state["outcome"] else Node.SUPERVISOR


def after_supervisor(state: State) -> Node:
    if state["outcome"] or state["task_id"] is None:
        return Node.FINALIZE
    return _worker(state)


def after_research(state: State) -> Node:
    return _next(
        state,
        {
            Decision.CALL_TOOL: Node.TOOL_GATE,
            Decision.RETRY: Node.RESEARCH,
            Decision.ANSWER: Node.REVIEWER,
        },
    )


def after_writer(state: State) -> Node:
    return Node.FINALIZE if state["outcome"] else Node.REVIEWER


def after_tool_gate(state: State) -> Node:
    return _next(state, {Decision.RUN_TOOL: Node.TOOL_EXEC, Decision.CONTINUE: Node.RESEARCH})


def after_tool_exec(state: State) -> Node:
    return _next(state, {Decision.CONTINUE: Node.RESEARCH, Decision.ASK_OUTCOME: Node.TOOL_GATE})


def after_reviewer(state: State) -> Node:
    if not state["outcome"] and state["decision"] == Decision.ESCALATE:
        return Node.HUMAN_REVIEW
    return after_human_review(state)


def after_human_review(state: State) -> Node:
    if not state["outcome"] and state["decision"] == Decision.REVISE:
        return _worker(state)
    return _next(state, {Decision.APPROVE: Node.SUPERVISOR})


def after_finalize(state: State) -> str:
    return Node.SAVE_MEMORY if state["outcome"] == RunStatus.SUCCEEDED else "__end__"


def _worker(state: State) -> Node:
    return Node.RESEARCH if current_task(state).worker is WorkerKind.RESEARCH else Node.WRITER


def _next(state: State, branches: dict[Decision, Node]) -> Node:
    if state["outcome"]:
        return Node.FINALIZE
    return branches[Decision(state["decision"] or "")]
