"""Wires nodes and routes together, and applies the guardrails around every node."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from maw.graph import guards, routing
from maw.graph.deps import GraphDeps, NodeContext, emit
from maw.graph.nodes.finalize import finalize
from maw.graph.nodes.human_review import human_review
from maw.graph.nodes.load_memory import load_memory
from maw.graph.nodes.planner import planner
from maw.graph.nodes.research import research
from maw.graph.nodes.reviewer import reviewer
from maw.graph.nodes.save_memory import save_memory
from maw.graph.nodes.supervisor import supervisor
from maw.graph.nodes.tool_exec import tool_exec
from maw.graph.nodes.tool_gate import tool_gate
from maw.graph.nodes.writer import writer
from maw.graph.routing import Node
from maw.graph.state import State, Update, run_limits, to_plain
from maw.llm.base import LLMError
from maw.llm.metering import TokenBudgetExceeded, TokenMeter
from maw.schemas.enums import RunStatus
from maw.schemas.events import NodeFinished, NodeStarted
from maw.schemas.limits import RunLimits

type WorkNode = Callable[[State, NodeContext], Update]
type InterruptNode = Callable[[State], Update]
type Graph = CompiledStateGraph[State, None, State, State]


class _GraphNode(Protocol):
    def __call__(self, state: State) -> Update: ...


_WORK_NODES: dict[Node, WorkNode] = {
    Node.LOAD_MEMORY: load_memory,
    Node.PLANNER: planner,
    Node.SUPERVISOR: supervisor,
    Node.RESEARCH: research,
    Node.WRITER: writer,
    Node.TOOL_EXEC: tool_exec,
    Node.REVIEWER: reviewer,
    Node.FINALIZE: finalize,
    Node.SAVE_MEMORY: save_memory,
}
_INTERRUPT_NODES: dict[Node, InterruptNode] = {Node.TOOL_GATE: tool_gate, Node.HUMAN_REVIEW: human_review}
# These run after a cap was hit, to keep partial results.
_UNCAPPED = {Node.FINALIZE, Node.SAVE_MEMORY}

_ROUTES: dict[Node, tuple[Callable[[State], str], list[str]]] = {
    Node.LOAD_MEMORY: (routing.after_load_memory, [Node.PLANNER, Node.FINALIZE]),
    Node.PLANNER: (routing.after_planner, [Node.SUPERVISOR, Node.FINALIZE]),
    Node.SUPERVISOR: (routing.after_supervisor, [Node.RESEARCH, Node.WRITER, Node.FINALIZE]),
    Node.RESEARCH: (
        routing.after_research,
        [Node.TOOL_GATE, Node.RESEARCH, Node.REVIEWER, Node.FINALIZE],
    ),
    Node.WRITER: (routing.after_writer, [Node.REVIEWER, Node.FINALIZE]),
    Node.TOOL_GATE: (routing.after_tool_gate, [Node.TOOL_EXEC, Node.RESEARCH, Node.FINALIZE]),
    Node.TOOL_EXEC: (routing.after_tool_exec, [Node.RESEARCH, Node.TOOL_GATE, Node.FINALIZE]),
    Node.REVIEWER: (
        routing.after_reviewer,
        [Node.SUPERVISOR, Node.RESEARCH, Node.WRITER, Node.HUMAN_REVIEW, Node.FINALIZE],
    ),
    Node.HUMAN_REVIEW: (
        routing.after_human_review,
        [Node.SUPERVISOR, Node.RESEARCH, Node.WRITER, Node.FINALIZE],
    ),
    Node.FINALIZE: (routing.after_finalize, [Node.SAVE_MEMORY, "__end__"]),
}


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver[Any]) -> Graph:
    graph = StateGraph[State, None, State, State](State)
    for name, work in _WORK_NODES.items():
        graph.add_node(name, _work_node(name, work, deps))
    for name, pause in _INTERRUPT_NODES.items():
        graph.add_node(name, _interrupt_node(pause))
    graph.add_edge(START, Node.LOAD_MEMORY)
    for name, (route, targets) in _ROUTES.items():
        graph.add_conditional_edges(name, route, targets)
    graph.add_edge(Node.SAVE_MEMORY, "__end__")
    return graph.compile(checkpointer=checkpointer)


def run_config(run_id: str, limits: RunLimits) -> RunnableConfig:
    return {
        "configurable": {"thread_id": run_id},
        "recursion_limit": guards.recursion_limit(limits.max_steps),
    }


def _work_node(name: Node, node: WorkNode, deps: GraphDeps) -> _GraphNode:
    def run(state: State) -> Update:
        deps.before_node()
        tokens_used = state["tokens_used"] + deps.lost_tokens
        actual: State = {
            **state,
            "tokens_used": tokens_used,
            "active_seconds": state["active_seconds"] + deps.lost_seconds,
        }
        if name not in _UNCAPPED and (reason := guards.exceeded(actual)):
            return _stop(RunStatus.LIMIT_EXCEEDED, reason)
        started = deps.clock()
        step = state["step_count"] + 1
        meter = TokenMeter(
            run_id=state["run_id"],
            node=name,
            used=tokens_used,
            limit=run_limits(state).max_tokens,
            sink=deps.usage,
            clock=deps.clock,
        )
        emit(NodeStarted(node=name, step=step))
        try:
            update = node(state, NodeContext(deps=deps, meter=meter))
        except TokenBudgetExceeded as exc:
            update = _stop(RunStatus.LIMIT_EXCEEDED, str(exc))
        except LLMError as exc:
            if exc.retryable:
                raise  # the last checkpoint is intact, so the runtime can try this node again later
            update = _stop(RunStatus.FAILED, str(exc))
        emit(NodeFinished(node=name, step=step, tokens_used=meter.spent))
        return to_plain(update) | {
            "step_count": 1,
            "tokens_used": meter.spent,
            "active_seconds": deps.clock() - started,
        }

    return run


def _interrupt_node(node: InterruptNode) -> _GraphNode:
    """No events, no timing, and no try/except: this runs again from the top on resume."""

    def run(state: State) -> Update:
        if reason := guards.exceeded(state):
            return _stop(RunStatus.LIMIT_EXCEEDED, reason)
        return to_plain(node(state)) | {"step_count": 1}

    return run


def _stop(outcome: RunStatus, error: str) -> Update:
    return {"outcome": outcome.value, "error": error}
