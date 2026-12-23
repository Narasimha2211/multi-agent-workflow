"""SQLAlchemy 2.0 models. LangGraph's checkpoint tables are separate: its own ``setup()`` manages them."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from maw.schemas.enums import (
    ApiKeyRole,
    ApprovalKind,
    ApprovalStatus,
    LLMCallStatus,
    MemoryKind,
    RiskLevel,
    RunStatus,
    ToolExecutionStatus,
)

# Deterministic constraint names keep migrations stable and reviewable.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {  # noqa: RUF012 - SQLAlchemy reads this as a plain class attribute
        str: Text,
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB(none_as_null=True),  # None is SQL NULL, not JSON null
    }


def _one_of(column: str, enum: type[StrEnum]) -> CheckConstraint:
    values = ", ".join(f"'{member.value}'" for member in enum)
    return CheckConstraint(f"{column} IN ({values})", name=f"{column}_valid")


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(Uuid, primary_key=True, server_default=text("gen_random_uuid()"))


def _created_at() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


def _run_fk() -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"))


class Workspace(Base):
    """Tenant boundary."""

    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(unique=True)
    created_at: Mapped[datetime] = _created_at()


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (
        _one_of("role", ApiKeyRole),
        CheckConstraint("octet_length(key_hash) = 32", name="key_hash_sha256"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    key_hash: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    label: Mapped[str]
    role: Mapped[str]
    created_at: Mapped[datetime] = _created_at()
    revoked_at: Mapped[datetime | None]


class WorkflowRun(Base):
    """One run. ``id`` is also the LangGraph ``thread_id``."""

    __tablename__ = "workflow_runs"
    __table_args__ = (
        _one_of("status", RunStatus),
        UniqueConstraint("workspace_id", "idempotency_key"),
        CheckConstraint(
            "(idempotency_key IS NULL) = (request_hash IS NULL)", name="idempotency_key_has_hash"
        ),
        CheckConstraint("(lease_owner IS NULL) = (lease_expires_at IS NULL)", name="lease_complete"),
        CheckConstraint("lease_owner IS NULL OR status = 'running'", name="lease_only_while_running"),
        CheckConstraint("active_ms >= 0", name="active_ms_non_negative"),
        Index("ix_workflow_runs_workspace_id_created_at", "workspace_id", text("created_at DESC")),
        # The sweeper looks for lost queued runs and expired leases.
        Index(
            "ix_workflow_runs_unfinished",
            "status",
            "lease_expires_at",
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    goal: Mapped[str]
    status: Mapped[str] = mapped_column(server_default=text("'queued'"))
    limits: Mapped[dict[str, Any]]
    # Refuse to resume a run whose checkpoint was written by an incompatible graph.
    graph_version: Mapped[int]

    idempotency_key: Mapped[str | None]
    request_hash: Mapped[str | None]

    lease_owner: Mapped[str | None]
    lease_expires_at: Mapped[datetime | None]
    lease_epoch: Mapped[int] = mapped_column(server_default=text("0"))  # +1 each time the lease is taken
    # Tries in a row that ended in a crash or a temporary error. Reset when the run makes progress.
    failed_attempts: Mapped[int] = mapped_column(server_default=text("0"))
    not_before: Mapped[datetime | None]  # backoff: a queued run may not start earlier
    active_ms: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    last_event_seq: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))

    final_output: Mapped[str | None]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())
    finished_at: Mapped[datetime | None]


class Approval(Base):
    """A question for a human."""

    __tablename__ = "approvals"
    __table_args__ = (
        _one_of("kind", ApprovalKind),
        _one_of("status", ApprovalStatus),
        UniqueConstraint("run_id", "dedupe_key"),
        UniqueConstraint("run_id", "id"),  # target of the tool_executions foreign key
        CheckConstraint("(kind = 'review') = (args_hash IS NULL)", name="tool_kinds_have_args_hash"),
        CheckConstraint(
            "(status IN ('approved', 'rejected')) = (decided_at IS NOT NULL)", name="decision_has_time"
        ),
        CheckConstraint("consumed_at IS NULL OR decided_at IS NOT NULL", name="consumed_after_decision"),
        Index(
            "uq_approvals_one_pending_per_run",
            "run_id",
            unique=True,
            postgresql_where=text("status = 'pending'"),
        ),
        Index("ix_approvals_pending_expiry", "expires_at", postgresql_where=text("status = 'pending'")),
        Index(
            "ix_approvals_unconsumed",
            "decided_at",
            postgresql_where=text("decided_at IS NOT NULL AND consumed_at IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = _run_fk()
    kind: Mapped[str]
    status: Mapped[str] = mapped_column(server_default=text("'pending'"))
    dedupe_key: Mapped[str]
    interrupt_id: Mapped[str]
    payload: Mapped[dict[str, Any]]
    args_hash: Mapped[str | None]
    feedback: Mapped[str | None]
    decided_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = _created_at()
    expires_at: Mapped[datetime]
    decided_at: Mapped[datetime | None]
    consumed_at: Mapped[datetime | None]


class ToolExecution(Base):
    """Ledger of tool calls. The row is written before the tool runs, so a lost result is detectable."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        _one_of("risk", RiskLevel),
        _one_of("status", ToolExecutionStatus),
        UniqueConstraint("run_id", "tool_call_id"),
        # The composite key means an approval from another run cannot be used.
        ForeignKeyConstraint(["run_id", "approval_id"], ["approvals.run_id", "approvals.id"]),
        CheckConstraint("risk <> 'risky' OR approval_id IS NOT NULL", name="risky_needs_approval"),
        CheckConstraint("attempts >= 1", name="attempts_positive"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = _run_fk()
    tool_call_id: Mapped[str]
    task_id: Mapped[str]
    tool_name: Mapped[str]
    risk: Mapped[str]
    approval_id: Mapped[uuid.UUID | None]
    args: Mapped[dict[str, Any]]
    args_hash: Mapped[str]
    status: Mapped[str] = mapped_column(server_default=text("'started'"))
    attempts: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    lease_epoch: Mapped[int]
    output: Mapped[dict[str, Any] | None]
    error: Mapped[str | None]
    duration_ms: Mapped[int | None]
    started_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None]


class LLMCall(Base):
    """Source of truth for token use: it survives a node that crashes before its checkpoint."""

    __tablename__ = "llm_calls"
    __table_args__ = (
        _one_of("status", LLMCallStatus),
        CheckConstraint("input_tokens >= 0 AND output_tokens >= 0", name="tokens_non_negative"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), index=True)
    node: Mapped[str]
    model_requested: Mapped[str]
    model_served: Mapped[str | None]
    input_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    latency_ms: Mapped[int]
    status: Mapped[str]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()


class RunEventRow(Base):
    """Append-only audit trail and SSE replay log (``schemas.events.RunEvent``)."""

    __tablename__ = "run_events"
    __table_args__ = (CheckConstraint("seq >= 1", name="seq_positive"),)

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workflow_runs.id", ondelete="CASCADE"), primary_key=True
    )
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    type: Mapped[str]
    node: Mapped[str | None]
    data: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = _created_at()


class Memory(Base):
    """Source of truth for semantic memory; Chroma is a rebuildable index of it."""

    __tablename__ = "memories"
    __table_args__ = (
        _one_of("kind", MemoryKind),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        Index("ix_memories_unindexed", "created_at", postgresql_where=text("indexed_at IS NULL")),
    )

    # Derived from workspace and normalized text, so saving the same memory twice is a no-op.
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    source_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("workflow_runs.id", ondelete="SET NULL")
    )
    kind: Mapped[str]
    text: Mapped[str]
    confidence: Mapped[float]
    embedding_version: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()
    indexed_at: Mapped[datetime | None]
