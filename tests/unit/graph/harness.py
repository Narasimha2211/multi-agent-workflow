"""Runs the real graph with scripted models and in-memory stores."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import JsonValue, TypeAdapter

from maw.graph.builder import build_graph, run_config
from maw.graph.deps import GraphDeps
from maw.graph.state import initial_state
from maw.llm.base import LLMResponse
from maw.llm.metering import ModelHandle
from maw.memory.checkpointer import create_serializer
from maw.schemas.approval import ApprovalDecision, ApprovalPayload, ReviewApproval
from maw.schemas.limits import RunLimits
from maw.tools.base import Tool
from maw.tools.executor import ToolExecutor
from maw.tools.registry import ToolRegistry
from tests.fakes import FakeLedger, FakeMemory, FakeUsageSink, ScriptedLLM, calls_tool

type Step = LLMResponse | Exception

NO_MEMORIES = calls_tool("save_memories", {"memories": []})


def task(task_id: str = "find", worker: str = "research", depends_on: Sequence[str] = ()) -> dict[str, Any]:
    return {
        "id": task_id,
        "objective": f"Objective of {task_id}",
        "worker": worker,
        "depends_on": list(depends_on),
        "acceptance_criteria": ["It is correct"],
    }


def plans(*tasks: dict[str, Any]) -> LLMResponse:
    return calls_tool("submit_plan", {"summary": "Approach", "tasks": list(tasks) or [task()]})


def reviews(passed: bool = True, confidence: float = 0.9, feedback: str = "Looks fine") -> LLMResponse:
    criteria: list[JsonValue] = [{"criterion": 1, "passed": passed, "evidence": "Seen"}]
    return calls_tool("submit_review", {"criteria": criteria, "confidence": confidence, "feedback": feedback})


class Harness:
    def __init__(
        self,
        *,
        planner: Iterable[Step] | None = None,
        worker: Iterable[Step] = (),
        reviewer: Iterable[Step] = (),
        tools: Sequence[Tool] = (),
        memory: FakeMemory | None = None,
        limits: RunLimits | None = None,
        clock: Callable[[], float] | None = None,
        max_output_tokens: int = 4_000,
    ) -> None:
        self.planner = ScriptedLLM([plans()] if planner is None else planner)
        self.worker = ScriptedLLM(worker)
        self.reviewer = ScriptedLLM(reviewer)
        self.ledger = FakeLedger()
        self.memory = memory or FakeMemory()
        self.usage = FakeUsageSink()
        self.limits = limits or RunLimits()
        self.run_id = str(uuid4())
        self.config = run_config(self.run_id, self.limits)
        self.saver = InMemorySaver(serde=create_serializer())
        self.deps = GraphDeps(
            planner=ModelHandle(self.planner, "planner-model", max_output_tokens),
            worker=ModelHandle(self.worker, "worker-model", max_output_tokens),
            reviewer=ModelHandle(self.reviewer, "reviewer-model", max_output_tokens),
            tools=ToolRegistry(tools),
            memory=self.memory,
            ledger=self.ledger,
            usage=self.usage,
            executor=ToolExecutor(sleep=lambda _: None),
            clock=clock or (lambda: 0.0),
        )
        self.graph = build_graph(self.deps, self.saver)
        self.events: list[dict[str, Any]] = []

    def restart(self) -> None:
        """What a new worker process has: a new graph and the same checkpoints."""
        self.graph = build_graph(self.deps, self.saver)

    def start(self) -> dict[str, Any]:
        return self.invoke(
            initial_state(
                run_id=self.run_id,
                workspace_id="00000000-0000-0000-0000-000000000001",
                goal="The goal",
                limits=self.limits,
                confidence_threshold=0.75,
            )
        )

    def resume(self, *, approved: bool, feedback: str | None = None, **changes: Any) -> dict[str, Any]:
        """Answer the pending approval the way the runtime does, copying ``args_hash`` from it."""
        payload = self.pending()
        args_hash = None if isinstance(payload, ReviewApproval) else payload.args_hash
        fields = {"approval_id": uuid4(), "approved": approved, "feedback": feedback, "args_hash": args_hash}
        decision = ApprovalDecision.model_validate(fields | changes)
        (interrupt,) = self.graph.get_state(self.config).interrupts
        return self.invoke(Command(resume={interrupt.id: decision.model_dump(mode="json")}))

    def invoke(self, value: Any) -> dict[str, Any]:
        self.events += self.graph.stream(value, self.config, stream_mode="custom", durability="sync")
        return self.state

    @property
    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = self.graph.get_state(self.config).values
        assert json.loads(json.dumps(state)) == state, "the checkpoint must hold only plain JSON"
        return state

    @property
    def paused(self) -> bool:
        return bool(self.graph.get_state(self.config).interrupts)

    def pending(self) -> ApprovalPayload:
        (interrupt,) = self.graph.get_state(self.config).interrupts
        adapter: TypeAdapter[ApprovalPayload] = TypeAdapter(ApprovalPayload)
        return adapter.validate_json(json.dumps(interrupt.value))

    def assert_scripts_finished(self) -> None:
        for llm in (self.planner, self.worker, self.reviewer):
            llm.assert_finished()
