"""Caps that stop a run. Pure functions of the state.

Counters are checkpointed, so a restart or a resume cannot reset them. ``llm.metering.TokenMeter`` also
enforces the token cap before every model call.
"""

from __future__ import annotations

from maw.graph.state import State, run_limits


def exceeded(state: State) -> str | None:
    """Why the run must stop before its next node, or None. Time spent waiting for approval does not count."""
    limits = run_limits(state)
    if state["step_count"] >= limits.max_steps:
        return f"step limit of {limits.max_steps} reached"
    if state["tokens_used"] >= limits.max_tokens:
        return f"token limit of {limits.max_tokens} reached"
    if state["active_seconds"] >= limits.max_active_seconds:
        return f"active time limit of {limits.max_active_seconds}s reached"
    return None


def can_revise(state: State) -> bool:
    """Whether the reviewer may still send the task back on its own."""
    return state["revisions"] < run_limits(state).max_revisions_per_task


def can_revise_for_human(state: State) -> bool:
    return state["human_revisions"] < run_limits(state).max_human_revisions


def can_call_tool(state: State) -> bool:
    return state["tool_calls"] < run_limits(state).max_tool_calls_per_task


def recursion_limit(max_steps: int) -> int:
    """LangGraph's own cap. It restarts on every resume, so it is only a backstop."""
    return max_steps + 10
