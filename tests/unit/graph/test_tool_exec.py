"""tool_exec is the last line of defence, so it is tested against states the graph should never produce."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.graph import START, StateGraph

from maw.graph.deps import NodeContext
from maw.graph.nodes.tool_exec import tool_exec
from maw.graph.state import State, Update
from maw.hashing import json_sha256
from maw.llm.metering import TokenMeter
from maw.schemas.enums import RiskLevel
from tests.fakes import FakeTool
from tests.unit.graph.harness import Harness
from tests.unit.graph.test_routing import make_state

ARGS = {"query": "hello"}
GRANT = {"execution_id": "t-1", "approval_id": "a", "args_hash": json_sha256({"query": "hello"})}


def run(tool: FakeTool, **changes: Any) -> Update:
    pending = {
        "execution_id": "t-1",
        "call_id": "c",
        "name": "send",
        "args": ARGS,
        "risk": "risky",
        "outcome_unknown": False,
    }
    state = make_state(task_id="t", **({"pending_tool": pending, "grant": GRANT} | changes))
    deps = Harness(tools=[tool]).deps
    meter = TokenMeter(run_id="r", node="n", used=0, limit=1, sink=deps.usage)

    def node(state: State) -> Update:
        return tool_exec(state, NodeContext(deps, meter))

    graph = StateGraph[State, None, State, State](State)
    graph.add_node("n", node)
    graph.add_edge(START, "n")
    return graph.compile().invoke(state)


def test_runs_with_a_matching_grant() -> None:
    tool = FakeTool("send", risk=RiskLevel.RISKY)
    assert run(tool)["outcome"] is None
    assert len(tool.calls) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"grant": None},
        {"grant": GRANT | {"execution_id": "t-0"}},
        {"grant": GRANT | {"args_hash": "0" * 64}},
        {
            "grant": None,
            "pending_tool": {
                "execution_id": "t-1",
                "call_id": "c",
                "name": "send",
                "args": ARGS,
                "risk": "safe",  # the state claims it is safe; the registry disagrees
                "outcome_unknown": False,
            },
        },
    ],
)
def test_refuses_a_risky_tool_without_a_matching_grant(changes: dict[str, Any]) -> None:
    tool = FakeTool("send", risk=RiskLevel.RISKY)
    assert run(tool, **changes)["outcome"] == "failed"
    assert tool.calls == []
