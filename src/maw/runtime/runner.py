"""Drives one run: start, resume, recover, and cancel.

Every entry point is safe to call twice or at the wrong time. Each takes the lease under a condition that only
holds when there is work to do. What to do next is read from the checkpoint and the database, never from the
caller.
"""

from __future__ import annotations

import json
import logging
import os
import random
import socket
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from typing import Any
from uuid import UUID

from langgraph.types import Command
from pydantic import TypeAdapter
from sqlalchemy import ColumnElement, Engine, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as upsert

from maw.db.models import Approval, LLMCall, WorkflowRun
from maw.graph.builder import Graph, build_graph, run_config
from maw.graph.deps import GraphDeps
from maw.graph.state import GRAPH_VERSION, State, dump, initial_state
from maw.jsontext import clean_text
from maw.llm.base import LLMError
from maw.llm.metering import ModelHandle
from maw.memory.base import MemoryStore
from maw.memory.checkpointer import CheckpointPool, FencedPostgresSaver
from maw.runtime.approvals import lock_run, supersede_pending
from maw.runtime.events import EventLog
from maw.runtime.lease import Lease, LeaseLost
from maw.runtime.stores import PostgresToolLedger, PostgresUsageSink
from maw.schemas.approval import ApprovalDecision, ApprovalPayload, ReviewApproval
from maw.schemas.enums import ApprovalStatus, RunStatus
from maw.schemas.events import ApprovalRequested, EventData, NodeStarted, RunStatusChanged
from maw.schemas.limits import RunLimits
from maw.settings import Settings
from maw.tools.executor import ToolExecutor
from maw.tools.registry import ToolRegistry

log = logging.getLogger(__name__)

MAX_BACKOFF_S = 300
_EVENT: TypeAdapter[EventData] = TypeAdapter(EventData)
_PAYLOAD: TypeAdapter[ApprovalPayload] = TypeAdapter(ApprovalPayload)
_DECIDED = (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED)


class RunCancelled(Exception):
    """Someone asked to cancel the run while it was running."""


class Outcome(StrEnum):
    FINISHED = "finished"
    PAUSED = "paused"  # waiting for a human
    RETRY = "retry"  # queued again; call ``start`` after ``retry_in_s``
    LEASE_LOST = "lease_lost"  # another worker took over
    SKIPPED = "skipped"  # nothing to do: a duplicate, or another worker is on it


@dataclass(frozen=True, slots=True)
class RunResult:
    outcome: Outcome
    retry_in_s: float | None = None


@dataclass(frozen=True, kw_only=True)
class Agents:
    """The parts of the graph that are the same for every run."""

    planner: ModelHandle
    worker: ModelHandle
    reviewer: ModelHandle
    tools: ToolRegistry
    memory: MemoryStore
    executor: ToolExecutor = field(default_factory=ToolExecutor)


class Runner:
    def __init__(
        self,
        *,
        engine: Engine,
        checkpoints: CheckpointPool,
        events: EventLog,
        agents: Agents,
        settings: Settings,
    ) -> None:
        self._engine = engine
        self._checkpoints = checkpoints
        self._events = events
        self._agents = agents
        self._settings = settings

    # --- entry points ---

    def start(self, run_id: UUID) -> RunResult:
        """Run a queued workflow. After a backoff, this continues from its checkpoint."""
        return self._run(
            run_id,
            WorkflowRun.status == RunStatus.QUEUED,
            or_(WorkflowRun.not_before.is_(None), WorkflowRun.not_before <= func.now()),
        )

    def resume(self, run_id: UUID, approval_id: UUID) -> RunResult:
        """Continue a paused run after ``approval_id`` was decided."""
        unconsumed = (
            select(Approval.id)
            .where(
                Approval.id == approval_id,
                Approval.run_id == run_id,
                Approval.status.in_(_DECIDED),
                Approval.consumed_at.is_(None),
            )
            .exists()
        )
        return self._run(
            run_id, WorkflowRun.status == RunStatus.AWAITING_APPROVAL, unconsumed, consumes=approval_id
        )

    def recover(self, run_id: UUID) -> RunResult:
        """Take over a run whose worker died."""
        return self._run(
            run_id,
            WorkflowRun.status == RunStatus.RUNNING,
            failed_attempts=WorkflowRun.failed_attempts + 1,
        )

    def cancel(self, run_id: UUID) -> bool:
        """Cancel now if nobody is working on the run; otherwise ask its worker to stop before the next node.

        False if the run does not exist or has already ended.
        """
        with self._events.transaction() as tx:
            status = lock_run(tx, run_id)
            if status is None or RunStatus(status).is_terminal:
                return False
            if status == RunStatus.RUNNING:
                tx.conn.execute(
                    update(WorkflowRun).where(WorkflowRun.id == run_id).values(cancel_requested=True)
                )
                return True
            tx.conn.execute(
                update(WorkflowRun)
                .where(WorkflowRun.id == run_id)
                .values(status=RunStatus.CANCELLED, cancel_requested=True, finished_at=func.now())
            )
            supersede_pending(tx, run_id)
            tx.emit(run_id, RunStatusChanged(status=RunStatus.CANCELLED))
        return True

    # --- one attempt ---

    def _run(
        self,
        run_id: UUID,
        *conditions: ColumnElement[bool],
        consumes: UUID | None = None,
        **changes: Any,
    ) -> RunResult:
        with self._events.transaction() as tx:
            lease = Lease.acquire(
                tx.conn,
                self._engine,
                run_id,
                *conditions,
                owner=f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}",
                ttl_s=self._settings.lease_ttl_s,
                heartbeat_s=self._settings.lease_heartbeat_s,
                not_before=None,
                **changes,
            )
            if lease is None:
                return RunResult(Outcome.SKIPPED)
            if consumes is not None:
                # Safe before the graph has moved: if this worker dies now, recovery finds the decision again.
                tx.conn.execute(
                    update(Approval).where(Approval.id == consumes).values(consumed_at=func.now())
                )
            tx.emit(run_id, RunStatusChanged(status=RunStatus.RUNNING))

        with lease:
            try:
                return self._advance(lease)
            except LeaseLost:
                log.warning("lost the lease of run %s", run_id)
                return RunResult(Outcome.LEASE_LOST)
            except RunCancelled:
                return self._guarded(lambda: self._finish(lease, RunStatus.CANCELLED))
            except Exception as exc:
                if not (isinstance(exc, LLMError) and exc.retryable):
                    log.exception("run %s failed unexpectedly", run_id)
                reason = str(exc) if isinstance(exc, LLMError) else f"unexpected {type(exc).__name__}"
                return self._guarded(lambda: self._retry_later(lease, reason))

    @staticmethod
    def _guarded(action: Callable[[], RunResult]) -> RunResult:
        try:
            return action()
        except LeaseLost:
            return RunResult(Outcome.LEASE_LOST)

    def _advance(self, lease: Lease) -> RunResult:
        with self._engine.connect() as conn:
            run = conn.execute(select(WorkflowRun.__table__).where(WorkflowRun.id == lease.run_id)).one()
            tokens = conn.scalar(
                select(func.coalesce(func.sum(LLMCall.input_tokens + LLMCall.output_tokens), 0)).where(
                    LLMCall.run_id == lease.run_id
                )
            )
        if run.cancel_requested:
            raise RunCancelled
        if run.failed_attempts >= self._settings.max_failed_attempts:
            return self._finish(
                lease, RunStatus.FAILED, error=f"gave up after {run.failed_attempts} failed attempts"
            )

        limits = RunLimits.model_validate(run.limits)
        config = run_config(str(lease.run_id), limits)
        saver = FencedPostgresSaver(self._checkpoints, before_write=lease.check)
        saved = saver.get_tuple(config)
        if saved is not None and run.graph_version != GRAPH_VERSION:
            error = f"started by graph version {run.graph_version}, but this worker runs {GRAPH_VERSION}"
            return self._finish(lease, RunStatus.FAILED, error=error)
        values = saved.checkpoint["channel_values"] if saved is not None else {}
        graph = build_graph(
            self._deps(
                lease,
                lost_tokens=max(0, int(tokens or 0) - values.get("tokens_used", 0)),
                lost_seconds=max(0.0, run.active_ms / 1000 - values.get("active_seconds", 0.0)),
            ),
            saver,
        )

        step: State | Command[Any] | None = None  # None continues from the checkpoint
        if saved is None:
            step = initial_state(
                run_id=str(run.id),
                workspace_id=str(run.workspace_id),
                goal=run.goal,
                limits=limits,
                confidence_threshold=self._settings.confidence_threshold,
            )
        while True:
            snapshot = graph.get_state(config)
            if snapshot.interrupts:
                (pause,) = snapshot.interrupts  # tasks run one at a time, so there is only ever one
                decision = self._pause(lease, pause.id, pause.value)
                if decision is None:
                    return RunResult(Outcome.PAUSED)
                step = Command(resume={pause.id: dump(decision)})
            elif step is None and not snapshot.next:
                state = snapshot.values
                return self._finish(
                    lease,
                    RunStatus(state["outcome"]),
                    error=state["error"],
                    final_output=state["final_output"],
                )
            self._stream(lease, graph, step, config)
            step = None

    def _deps(self, lease: Lease, *, lost_tokens: int, lost_seconds: float) -> GraphDeps:
        def before_node() -> None:
            if lease.check():
                raise RunCancelled

        agents = self._agents
        return GraphDeps(
            planner=agents.planner,
            worker=agents.worker,
            reviewer=agents.reviewer,
            tools=agents.tools,
            memory=agents.memory,
            executor=agents.executor,
            ledger=PostgresToolLedger(self._engine, lease),
            usage=PostgresUsageSink(self._engine),
            before_node=before_node,
            lost_tokens=lost_tokens,
            lost_seconds=lost_seconds,
        )

    def _stream(self, lease: Lease, graph: Graph, step: Any, config: Any) -> None:
        node: str | None = None
        progressed = False
        for raw in graph.stream(step, config, stream_mode="custom", durability="sync"):
            data = _EVENT.validate_json(json.dumps(raw))
            # A second node starts only after the first one's checkpoint was saved.
            reset = isinstance(data, NodeStarted) and node is not None and not progressed
            progressed = progressed or reset
            if isinstance(data, NodeStarted):
                node = data.node
            with self._events.transaction() as tx:
                lease.lock(tx.conn)
                if reset:
                    tx.conn.execute(
                        update(WorkflowRun).where(WorkflowRun.id == lease.run_id).values(failed_attempts=0)
                    )
                tx.emit(lease.run_id, data, node=node)

    # --- ways an attempt ends ---

    def _pause(self, lease: Lease, interrupt_id: str, raw: Any) -> ApprovalDecision | None:
        """Ask a human and release the run, or return the answer if there already is one."""
        payload = _PAYLOAD.validate_json(json.dumps(raw))
        args_hash = None if isinstance(payload, ReviewApproval) else payload.args_hash
        with self._events.transaction() as tx:
            if lease.lock(tx.conn):
                raise RunCancelled
            created = tx.conn.scalar(
                upsert(Approval)
                .values(
                    run_id=lease.run_id,
                    kind=payload.kind,
                    dedupe_key=payload.dedupe_key,
                    interrupt_id=interrupt_id,
                    payload=dump(payload),
                    args_hash=args_hash,
                    expires_at=func.now() + self._settings.approval_ttl,
                )
                .on_conflict_do_nothing(index_elements=["run_id", "dedupe_key"])
                .returning(Approval.id)
            )
            if created is None:
                approval = tx.conn.execute(
                    select(Approval.__table__).where(
                        Approval.run_id == lease.run_id, Approval.dedupe_key == payload.dedupe_key
                    )
                ).one()
                if approval.status in _DECIDED:
                    return ApprovalDecision(
                        approval_id=approval.id,
                        approved=approval.status == ApprovalStatus.APPROVED,
                        feedback=approval.feedback,
                        args_hash=approval.args_hash,
                    )
            else:
                tx.emit(lease.run_id, ApprovalRequested(approval_id=created, kind=payload.kind))
            tx.emit(lease.run_id, RunStatusChanged(status=RunStatus.AWAITING_APPROVAL))
            lease.release(tx.conn, RunStatus.AWAITING_APPROVAL, failed_attempts=0)
        return None

    def _finish(
        self, lease: Lease, status: RunStatus, *, error: str | None = None, final_output: str | None = None
    ) -> RunResult:
        with self._events.transaction() as tx:
            lease.lock(tx.conn)
            supersede_pending(tx, lease.run_id)
            tx.emit(lease.run_id, RunStatusChanged(status=status, error=error))
            lease.release(tx.conn, status, error=error, final_output=final_output, finished_at=func.now())
        return RunResult(Outcome.FINISHED)

    def _retry_later(self, lease: Lease, reason: str) -> RunResult:
        """Queue the run again after a growing, jittered delay. The checkpoint keeps finished work."""
        reason = clean_text(reason)
        with self._events.transaction() as tx:
            lease.lock(tx.conn)
            attempts = tx.conn.scalar(
                update(WorkflowRun)
                .where(WorkflowRun.id == lease.run_id)
                .values(failed_attempts=WorkflowRun.failed_attempts + 1)
                .returning(WorkflowRun.failed_attempts)
            )
            assert attempts is not None  # noqa: S101 - the row is locked
            if attempts < self._settings.max_failed_attempts:
                delay = min(MAX_BACKOFF_S, 5 * 2**attempts) * random.uniform(0.5, 1)  # noqa: S311
                tx.emit(lease.run_id, RunStatusChanged(status=RunStatus.QUEUED, error=reason))
                lease.release(tx.conn, RunStatus.QUEUED, not_before=func.now() + timedelta(seconds=delay))
                return RunResult(Outcome.RETRY, retry_in_s=delay)
        return self._finish(
            lease, RunStatus.FAILED, error=f"gave up after {attempts} failed attempts: {reason}"
        )
