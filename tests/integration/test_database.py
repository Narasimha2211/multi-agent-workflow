from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import Engine, func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from maw.db.models import Approval, Base, ToolExecution, WorkflowRun, Workspace

NOW = datetime.now(UTC)


def add_run(session: Session, **fields: Any) -> WorkflowRun:
    workspace = Workspace(name=str(uuid.uuid4()))
    session.add(workspace)
    session.flush()
    run = WorkflowRun(workspace_id=workspace.id, goal="g", limits={}, graph_version=1, **fields)
    return add(session, run)


def add[T: Base](session: Session, row: T) -> T:
    session.add(row)
    session.flush()
    return row


def approval(run: WorkflowRun, key: str, **fields: Any) -> Approval:
    defaults: dict[str, Any] = {
        "kind": "tool_call",
        "args_hash": "0" * 64,
        "expires_at": NOW + timedelta(hours=72),
    }
    return Approval(run_id=run.id, dedupe_key=key, interrupt_id="i", payload={}, **(defaults | fields))


def execution(run: WorkflowRun, **fields: Any) -> ToolExecution:
    defaults: dict[str, Any] = {"tool_call_id": "c1", "risk": "safe", "args_hash": "0" * 64}
    return ToolExecution(
        run_id=run.id, task_id="t", tool_name="x", args={}, lease_epoch=1, **(defaults | fields)
    )


def test_models_match_the_migrated_database(engine: Engine) -> None:
    with engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        assert compare_metadata(context, Base.metadata) == []


def test_migration_downgrades_and_upgrades(engine: Engine, alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    assert inspect(engine).get_table_names() == ["alembic_version"]
    command.upgrade(alembic_config, "head")
    assert set(Base.metadata.tables) < set(inspect(engine).get_table_names())


def test_run_has_one_pending_approval_at_a_time(session: Session) -> None:
    run = add_run(session)
    first = add(session, approval(run, "a"))
    with pytest.raises(IntegrityError, match="one_pending_per_run"), session.begin_nested():
        add(session, approval(run, "b"))
    first.status, first.decided_at = "approved", NOW
    session.flush()
    add(session, approval(run, "b"))


def test_approval_is_recorded_once_per_interrupt(session: Session) -> None:
    run = add_run(session)
    add(session, approval(run, "a", status="approved", decided_at=NOW))
    with pytest.raises(IntegrityError, match="dedupe_key"):
        add(session, approval(run, "a"))


def test_risky_tool_needs_an_approval_from_the_same_run(session: Session) -> None:
    run, other = add_run(session), add_run(session)
    mine = add(session, approval(run, "a", status="approved", decided_at=NOW))
    theirs = add(session, approval(other, "a", status="approved", decided_at=NOW))
    with pytest.raises(IntegrityError, match="risky_needs_approval"), session.begin_nested():
        add(session, execution(run, risk="risky"))
    with pytest.raises(IntegrityError, match="fk_tool_executions_run_id_approvals"), session.begin_nested():
        add(session, execution(run, risk="risky", approval_id=theirs.id))
    add(session, execution(run, risk="risky", approval_id=mine.id))


def test_tool_call_is_recorded_once_per_run(session: Session) -> None:
    run = add_run(session)
    add(session, execution(run))
    with pytest.raises(IntegrityError, match="tool_call_id"):
        add(session, execution(run))


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"status": "paused"}, "status_valid"),
        ({"idempotency_key": "k"}, "idempotency_key_has_hash"),
        ({"status": "running", "lease_owner": "w1"}, "lease_complete"),
        ({"status": "queued", "lease_owner": "w1", "lease_expires_at": NOW}, "lease_only_while_running"),
    ],
)
def test_run_rejects_inconsistent_state(session: Session, fields: dict[str, Any], constraint: str) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        add_run(session, **fields)


def test_deleting_a_workspace_removes_its_runs_and_history(session: Session) -> None:
    run = add_run(session)
    approved = add(session, approval(run, "a", status="approved", decided_at=NOW))
    add(session, execution(run, risk="risky", approval_id=approved.id))
    session.delete(session.get_one(Workspace, run.workspace_id))
    session.flush()
    for model in (WorkflowRun, Approval, ToolExecution):
        assert session.scalar(select(func.count()).select_from(model)) == 0
