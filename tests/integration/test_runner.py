"""The runner against real Postgres and Redis, with scripted models."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
import redis
from sqlalchemy import func, inspect

from maw.db.models import Approval, Base, LLMCall, RunEventRow, ToolExecution, WorkflowRun
from maw.llm.base import LLMError, LLMRequest, LLMResponse
from maw.llm.metering import ModelHandle
from maw.memory.null import NullMemory
from maw.runtime import approvals
from maw.runtime.approvals import ApprovalClosedError, ApprovalNotFoundError
from maw.runtime.events import channel
from maw.runtime.runner import Agents, Outcome
from maw.schemas.enums import RiskLevel
from maw.schemas.events import RunEvent
from maw.schemas.limits import RunLimits
from maw.tools.base import Tool
from maw.tools.registry import ToolRegistry
from maw.worker.sweeper import SweepReport, sweep
from tests.fakes import FakeInput, FakeTool, ScriptedLLM, calls_tool, says
from tests.integration.conftest import World
from tests.integration.rules import lines, rule_agents
from tests.unit.graph.harness import NO_MEMORIES, plans, reviews

ROOT = Path(__file__).parents[2]

type Step = LLMResponse | Exception


def agents(
    *,
    planner: Iterable[Step] = (),
    worker: Iterable[Step] = (),
    reviewer: Iterable[Step] = (),
    tools: Iterable[Tool] = (),
) -> Agents:
    """Roles left empty fail the test if they are called."""
    return Agents(
        planner=ModelHandle(ScriptedLLM(planner), "p"),
        worker=ModelHandle(ScriptedLLM(worker), "w"),
        reviewer=ModelHandle(ScriptedLLM(reviewer), "r"),
        tools=ToolRegistry(tools),
        memory=NullMemory(),
    )


class Queue:
    """Records what the sweeper wants to run."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def start(self, run_id: UUID) -> None:
        self.calls.append(("start", str(run_id)))

    def resume(self, run_id: UUID, approval_id: UUID) -> None:
        self.calls.append(("resume", str(run_id), str(approval_id)))

    def recover(self, run_id: UUID) -> None:
        self.calls.append(("recover", str(run_id)))


def risky_tool() -> FakeTool:
    return FakeTool("send", risk=RiskLevel.RISKY)


SEND = calls_tool("send", {"query": "hello"})


# --- normal execution ---


def test_run_from_start_to_finish(world: World) -> None:
    runtime = world.runtime(
        agents(planner=[plans()], worker=[says("The answer"), NO_MEMORIES], reviewer=[reviews()])
    )
    run_id = world.create_run()
    with runtime.redis.pubsub() as subscriber:
        subscriber.subscribe(channel(run_id))
        assert runtime.runner.start(run_id).outcome is Outcome.FINISHED
        published = []
        while (message := subscriber.get_message(timeout=0.2)) is not None:
            if message["type"] == "message":
                published.append(RunEvent.model_validate_json(message["data"]))

    run = world.run(run_id)
    assert (run.status, run.final_output, run.error) == ("succeeded", "The answer", None)
    assert (run.lease_owner, run.lease_expires_at, run.finished_at is not None) == (None, None, True)
    assert [call.node for call in world.rows(LLMCall, run_id)] == [
        "planner",
        "research",
        "reviewer",
        "save_memory",
    ]
    stored = sorted(world.rows(RunEventRow, run_id), key=lambda row: row.seq)
    assert [row.seq for row in stored] == list(range(1, run.last_event_seq + 1))
    assert [(e.seq, e.data.type, e.node) for e in published] == [(r.seq, r.type, r.node) for r in stored]
    assert (stored[0].data["status"], stored[-1].data["status"]) == ("running", "succeeded")


def test_checkpoints_live_in_their_own_schema(world: World) -> None:
    tables = inspect(world.engine)
    assert "checkpoints" in tables.get_table_names(schema="langgraph")
    assert set(tables.get_table_names()) == {*Base.metadata.tables, "alembic_version"}


def test_text_postgres_rejects_is_cleaned(world: World) -> None:
    tool = FakeTool("search")
    runtime = world.runtime(
        agents(
            planner=[plans()],
            worker=[calls_tool("search", {"query": "a\0b"}), says("An\0swer \ud800"), NO_MEMORIES],
            reviewer=[reviews()],
            tools=[tool],
        )
    )
    run_id = world.create_run()
    assert runtime.runner.start(run_id).outcome is Outcome.FINISHED
    assert world.run(run_id).final_output == "Answer ?"
    assert tool.calls == [FakeInput(query="ab")]


def test_limits_come_from_the_run(world: World) -> None:
    runtime = world.runtime(agents(planner=[plans()]))
    run_id = world.create_run(limits=RunLimits(max_steps=2).model_dump())
    runtime.runner.start(run_id)
    assert (world.run(run_id).status, world.run(run_id).error) == (
        "limit_exceeded",
        "step limit of 2 reached",
    )


# --- approval ---


def pause_on_risky_tool(world: World) -> UUID:
    run_id = world.create_run()
    runtime = world.runtime(agents(planner=[plans()], worker=[SEND], tools=[risky_tool()]))
    assert runtime.runner.start(run_id).outcome is Outcome.PAUSED
    return run_id


def test_pause_then_approve_and_resume_on_another_worker(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    run, approval = world.run(run_id), world.pending(run_id)
    assert (run.status, run.lease_owner) == ("awaiting_approval", None)  # no worker is held
    assert approval.payload["args"] == {"query": "hello"}
    assert approval.expires_at - approval.created_at == timedelta(hours=72)
    assert world.rows(ToolExecution, run_id) == []

    tool = risky_tool()
    other = world.runtime(agents(worker=[says("Sent"), NO_MEMORIES], reviewer=[reviews()], tools=[tool]))
    assert other.runner.resume(run_id, approval.id).outcome is Outcome.SKIPPED  # not decided yet
    assert approvals.decide(other.events, approval.id, approved=True) == run_id
    assert other.runner.resume(run_id, approval.id).outcome is Outcome.FINISHED

    assert world.run(run_id).status == "succeeded"
    assert tool.calls == [FakeInput(query="hello")]
    (execution,) = world.rows(ToolExecution, run_id)
    assert (execution.status, execution.approval_id) == ("succeeded", approval.id)
    assert execution.args_hash == approval.args_hash
    assert other.runner.resume(run_id, approval.id).outcome is Outcome.SKIPPED  # a duplicate message
    assert len(tool.calls) == 1


def test_reject_with_feedback_reaches_the_agent(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    tool = risky_tool()
    setup = agents(worker=[says("Not sent"), NO_MEMORIES], reviewer=[reviews()], tools=[tool])
    runtime = world.runtime(setup)
    approval = world.pending(run_id)
    approvals.decide(runtime.events, approval.id, approved=False, feedback="Wrong person")
    runtime.runner.resume(run_id, approval.id)
    assert (world.run(run_id).status, tool.calls) == ("succeeded", [])
    worker = setup.worker.client
    assert isinstance(worker, ScriptedLLM)
    assert "Wrong person" in worker.requests[0].messages[-1].content


def test_only_the_first_of_many_decisions_counts(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    runtime = world.runtime(agents())
    approval = world.pending(run_id)

    def decide(approved: bool) -> bool:
        try:
            approvals.decide(runtime.events, approval.id, approved=approved)
        except ApprovalClosedError:
            return False
        return True

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(decide, [True, False] * 4)) == 1
    with pytest.raises(ApprovalNotFoundError):
        approvals.decide(runtime.events, uuid4(), approved=True)


def test_unanswered_approval_expires_and_cannot_be_decided_late(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    runtime = world.runtime(agents())
    approval, queue = world.pending(run_id), Queue()
    assert sweep(world.engine, runtime.events, queue) == SweepReport()  # still within 72 hours

    world.set(Approval, approval.id, expires_at=func.now())
    with pytest.raises(ApprovalClosedError):
        approvals.decide(runtime.events, approval.id, approved=True)
    assert sweep(world.engine, runtime.events, queue) == SweepReport(expired=1)
    assert world.run(run_id).status == "expired"
    assert [a.status for a in world.rows(Approval, run_id)] == ["expired"]
    assert queue.calls == []


# --- duplicates and leases ---


class BlockingLLM:
    """Holds a model call open until the test lets go."""

    def __init__(self, response: LLMResponse) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._response = response

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.entered.set()
        assert self.release.wait(20)
        return self._response


def blocked_run(world: World, **settings: Any) -> tuple[UUID, BlockingLLM, Any, ThreadPoolExecutor]:
    """A run whose worker is in the middle of the planner's model call."""
    llm = BlockingLLM(plans())
    rest = agents(worker=[says("Done"), NO_MEMORIES], reviewer=[reviews()])
    runtime = world.runtime(
        Agents(
            planner=ModelHandle(llm, "p"),
            worker=rest.worker,
            reviewer=rest.reviewer,
            tools=rest.tools,
            memory=rest.memory,
        ),
        **settings,
    )
    run_id = world.create_run()
    pool = ThreadPoolExecutor(1)
    future = pool.submit(runtime.runner.start, run_id)
    assert llm.entered.wait(10)
    return run_id, llm, future, pool


def test_duplicate_delivery_is_rejected_while_the_first_worker_runs(world: World) -> None:
    run_id, llm, first, pool = blocked_run(world)
    with pool:
        second = world.runtime(agents())  # any model call would fail the test
        assert second.runner.start(run_id).outcome is Outcome.SKIPPED
        assert second.runner.recover(run_id).outcome is Outcome.SKIPPED
        llm.release.set()
        assert first.result(20).outcome is Outcome.FINISHED
    assert second.runner.start(run_id).outcome is Outcome.SKIPPED  # and after it has finished
    run = world.run(run_id)
    assert (run.status, run.lease_epoch) == ("succeeded", 1)


def test_simultaneous_deliveries_have_one_winner(world: World) -> None:
    run_id = world.create_run()
    runtimes = [
        world.runtime(
            agents(planner=[plans()], worker=[says("Done"), NO_MEMORIES], reviewer=[reviews()]),
            db_pool_size=2,
        )
        for _ in range(4)
    ]
    with ThreadPoolExecutor(4) as pool:
        outcomes = [r.outcome for r in pool.map(lambda runtime: runtime.runner.start(run_id), runtimes)]
    assert sorted(outcomes) == ["finished", "skipped", "skipped", "skipped"]
    assert len(world.rows(LLMCall, run_id)) == 4


def test_heartbeat_keeps_the_lease_during_a_long_call(world: World) -> None:
    run_id, llm, first, pool = blocked_run(world)
    with pool:
        before = world.run(run_id).lease_expires_at
        time.sleep(2.5)
        after = world.run(run_id)
        assert before is not None
        assert after.lease_expires_at is not None
        assert after.lease_expires_at > before
        assert after.active_ms >= 1_000
        llm.release.set()
        assert first.result(20).outcome is Outcome.FINISHED


def test_worker_that_lost_its_lease_cannot_write(world: World) -> None:
    run_id, llm, stalled, pool = blocked_run(world, lease_heartbeat_s=60, lease_ttl_s=300)
    with pool:
        world.let_lease_expire(run_id)
        second = world.runtime(
            agents(planner=[plans()], worker=[says("Second"), NO_MEMORIES], reviewer=[reviews()])
        )
        assert second.runner.recover(run_id).outcome is Outcome.FINISHED
        events = world.run(run_id).last_event_seq
        llm.release.set()
        assert stalled.result(20).outcome is Outcome.LEASE_LOST
    run = world.run(run_id)
    assert (run.status, run.final_output, run.last_event_seq) == ("succeeded", "Second", events)


# --- crashes ---


def run_child(env: dict[str, str], directory: Path, *args: str) -> int:
    command = [sys.executable, "-m", "tests.integration.child", str(directory), *args]
    done = subprocess.run(command, cwd=ROOT, env=env, timeout=30, capture_output=True, text=True)
    assert done.returncode in (0, -9), done.stderr
    return done.returncode


def test_crash_in_the_middle_of_a_node_continues_from_the_checkpoint(
    world: World, child_env: dict[str, str], tmp_path: Path
) -> None:
    run_id = world.create_run("crash-llm")
    assert run_child(child_env, tmp_path, "start", str(run_id)) == -9
    assert world.run(run_id).status == "running"  # the dead worker could not clean up

    runtime = world.runtime(rule_agents(tmp_path))
    queue = Queue()
    assert runtime.runner.recover(run_id).outcome is Outcome.SKIPPED  # its lease is still valid
    world.let_lease_expire(run_id)
    assert sweep(world.engine, runtime.events, queue) == SweepReport(recovered=1)
    assert queue.calls == [("recover", str(run_id))]
    assert runtime.runner.recover(run_id).outcome is Outcome.FINISHED

    assert world.run(run_id).status == "succeeded"
    calls = lines(tmp_path, "llm_calls")
    assert calls.count("submit_plan") == 1  # finished work is not repeated
    assert calls.count("None") == 2  # only the interrupted node is


def test_crash_inside_a_risky_tool_asks_a_human_and_never_repeats_it(
    world: World, child_env: dict[str, str], tmp_path: Path
) -> None:
    run_id = world.create_run("risky")
    runtime = world.runtime(rule_agents(tmp_path))
    assert runtime.runner.start(run_id).outcome is Outcome.PAUSED
    first = world.pending(run_id)
    approvals.decide(runtime.events, first.id, approved=True)
    assert run_child(child_env, tmp_path, "resume", str(run_id), str(first.id)) == -9
    assert [e.status for e in world.rows(ToolExecution, run_id)] == ["started"]

    world.let_lease_expire(run_id)
    assert runtime.runner.recover(run_id).outcome is Outcome.PAUSED
    question = world.pending(run_id)
    assert question.kind == "tool_outcome_unknown"
    assert [e.status for e in world.rows(ToolExecution, run_id)] == ["unknown"]

    approvals.decide(runtime.events, question.id, approved=True)
    assert runtime.runner.resume(run_id, question.id).outcome is Outcome.FINISHED
    assert world.run(run_id).status == "succeeded"
    assert len(lines(tmp_path, "sent")) == 1


def test_crash_right_after_taking_a_decision_still_applies_it(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    tool = risky_tool()
    runtime = world.runtime(agents(worker=[says("Sent"), NO_MEMORIES], reviewer=[reviews()], tools=[tool]))
    approval = world.pending(run_id)
    approvals.decide(runtime.events, approval.id, approved=True)
    # What ``resume`` commits before it touches the graph.
    world.set(Approval, approval.id, consumed_at=func.now())
    world.set(WorkflowRun, run_id, status="running")
    assert runtime.runner.recover(run_id).outcome is Outcome.FINISHED
    assert len(tool.calls) == 1


def test_a_run_that_keeps_killing_its_worker_is_given_up(world: World) -> None:
    run_id = world.create_run(status="running", failed_attempts=4)
    runtime = world.runtime(agents())
    assert runtime.runner.recover(run_id).outcome is Outcome.FINISHED
    run = world.run(run_id)
    assert (run.status, run.error) == ("failed", "gave up after 5 failed attempts")


def test_run_paused_by_another_graph_version_is_not_resumed(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    world.set(WorkflowRun, run_id, graph_version=0)
    runtime = world.runtime(agents())
    approval = world.pending(run_id)
    approvals.decide(runtime.events, approval.id, approved=True)
    runtime.runner.resume(run_id, approval.id)
    run = world.run(run_id)
    assert run.status == "failed"
    assert "graph version 0" in (run.error or "")


# --- temporary errors ---


def test_temporary_error_is_retried_after_a_backoff(world: World) -> None:
    runtime = world.runtime(
        agents(
            planner=[plans()],
            worker=[LLMError("overloaded", retryable=True), says("Done"), NO_MEMORIES],
            reviewer=[reviews()],
        )
    )
    run_id = world.create_run()
    result = runtime.runner.start(run_id)
    assert result.outcome is Outcome.RETRY
    assert 5 <= (result.retry_in_s or 0) <= 10
    run = world.run(run_id)
    assert (run.status, run.failed_attempts) == ("queued", 1)
    assert runtime.runner.start(run_id).outcome is Outcome.SKIPPED  # too early

    world.set(WorkflowRun, run_id, not_before=func.now())
    assert runtime.runner.start(run_id).outcome is Outcome.FINISHED
    run = world.run(run_id)
    assert (run.status, run.failed_attempts) == ("succeeded", 0)  # progress resets the count


def test_repeated_errors_fail_the_run(world: World) -> None:
    down: list[Step] = [LLMError("overloaded", retryable=True)] * 3
    runtime = world.runtime(agents(planner=down), max_failed_attempts=3)
    run_id = world.create_run()
    outcomes = []
    for _ in range(3):
        outcomes.append(runtime.runner.start(run_id).outcome)
        world.set(WorkflowRun, run_id, not_before=None)
    assert outcomes == ["retry", "retry", "finished"]
    run = world.run(run_id)
    assert (run.status, run.error) == ("failed", "gave up after 3 failed attempts: overloaded")


def test_redis_outage_does_not_stop_a_run(world: World) -> None:
    runtime = world.runtime(
        agents(planner=[plans()], worker=[says("Done"), NO_MEMORIES], reviewer=[reviews()]),
        redis_url="redis://127.0.0.1:1/0",
    )
    run_id = world.create_run()
    assert runtime.runner.start(run_id).outcome is Outcome.FINISHED
    with pytest.raises(redis.ConnectionError):
        runtime.redis.ping()


# --- cancellation ---


def test_cancelling_a_paused_run_supersedes_its_approval(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    runtime = world.runtime(agents())
    approval = world.pending(run_id)
    assert runtime.runner.cancel(run_id)
    assert world.run(run_id).status == "cancelled"
    assert [a.status for a in world.rows(Approval, run_id)] == ["superseded"]
    with pytest.raises(ApprovalClosedError):
        approvals.decide(runtime.events, approval.id, approved=True)
    assert runtime.runner.resume(run_id, approval.id).outcome is Outcome.SKIPPED
    assert not runtime.runner.cancel(run_id)


def test_cancelling_after_approval_but_before_resume_wins(world: World) -> None:
    run_id = pause_on_risky_tool(world)
    runtime = world.runtime(agents())
    approval = world.pending(run_id)
    approvals.decide(runtime.events, approval.id, approved=True)
    assert runtime.runner.cancel(run_id)
    assert runtime.runner.resume(run_id, approval.id).outcome is Outcome.SKIPPED
    assert world.rows(ToolExecution, run_id) == []


def test_cancelling_a_queued_run(world: World) -> None:
    run_id = world.create_run()
    runtime = world.runtime(agents())
    assert runtime.runner.cancel(run_id)
    assert runtime.runner.start(run_id).outcome is Outcome.SKIPPED
    assert not runtime.runner.cancel(uuid4())


def test_cancelling_a_running_run_stops_it_before_the_next_node(world: World) -> None:
    run_id, llm, running, pool = blocked_run(world)
    with pool:
        assert world.runtime(agents()).runner.cancel(run_id)
        assert world.run(run_id).status == "running"
        llm.release.set()
        assert running.result(20).outcome is Outcome.FINISHED
    assert world.run(run_id).status == "cancelled"
    assert [call.node for call in world.rows(LLMCall, run_id)] == ["planner"]


# --- sweeper ---


def test_sweeper_requeues_lost_messages_once_per_grace_period(world: World) -> None:
    long_ago = func.now() - timedelta(minutes=5)
    lost = world.create_run(updated_at=long_ago)
    world.create_run()  # just queued: its message is still on the way
    world.create_run(updated_at=long_ago, not_before=func.now() + timedelta(minutes=5))  # backing off
    paused = pause_on_risky_tool(world)
    runtime, queue = world.runtime(agents()), Queue()
    approval = world.pending(paused)
    approvals.decide(runtime.events, approval.id, approved=True)
    assert sweep(world.engine, runtime.events, Queue()).resumed == 0  # decided just now
    world.set(Approval, approval.id, decided_at=long_ago)
    world.set(WorkflowRun, lost, updated_at=long_ago)

    assert sweep(world.engine, runtime.events, queue) == SweepReport(started=1, resumed=1)
    assert queue.calls == [("start", str(lost)), ("resume", str(paused), str(approval.id))]
    assert sweep(world.engine, runtime.events, queue).started == 0
