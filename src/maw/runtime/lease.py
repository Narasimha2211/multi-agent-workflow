"""Makes sure one worker at a time owns a run.

A lease is a row state with an expiry, renewed by a heartbeat thread. Every acquisition increments
``lease_epoch``, and a worker's writes are conditional on its epoch, so a worker that stalled and woke up
later cannot act. All times come from the database clock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from datetime import timedelta
from types import TracebackType
from typing import Any, Self
from uuid import UUID

from sqlalchemy import ColumnElement, Connection, Engine, func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from maw.db.models import WorkflowRun
from maw.schemas.enums import RunStatus

log = logging.getLogger(__name__)


class LeaseLost(Exception):
    """Another worker owns the run now. Stop without touching it."""


def expired() -> ColumnElement[bool]:
    return or_(WorkflowRun.lease_expires_at.is_(None), WorkflowRun.lease_expires_at < func.now())


class Lease:
    """Use as a context manager to keep it alive with heartbeats."""

    def __init__(
        self, engine: Engine, run_id: UUID, *, owner: str, epoch: int, ttl_s: float, heartbeat_s: float
    ) -> None:
        self.run_id = run_id
        self.epoch = epoch
        self._engine = engine
        self._owner = owner
        self._ttl_s = ttl_s
        self._heartbeat_s = heartbeat_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name=f"lease-{run_id}", daemon=True)
        self._clock_lock = threading.Lock()
        self._accounted_until = time.monotonic()

    @classmethod
    def acquire(
        cls,
        conn: Connection,
        engine: Engine,
        run_id: UUID,
        *conditions: ColumnElement[bool],
        owner: str,
        ttl_s: float,
        heartbeat_s: float,
        **changes: Any,
    ) -> Self | None:
        """Take the lease if the run matches ``conditions`` and nobody holds it. Only one caller can win."""
        epoch = conn.execute(
            update(WorkflowRun)
            .where(WorkflowRun.id == run_id, expired(), *conditions)
            .values(
                status=RunStatus.RUNNING,
                lease_owner=owner,
                lease_expires_at=func.now() + timedelta(seconds=ttl_s),
                lease_epoch=WorkflowRun.lease_epoch + 1,
                **changes,
            )
            .returning(WorkflowRun.lease_epoch)
        ).scalar_one_or_none()
        if epoch is None:
            return None
        return cls(engine, run_id, owner=owner, epoch=epoch, ttl_s=ttl_s, heartbeat_s=heartbeat_s)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stop.set()
        self._thread.join()

    def _is_mine(self) -> Sequence[ColumnElement[bool]]:
        return (
            WorkflowRun.id == self.run_id,
            WorkflowRun.lease_epoch == self.epoch,
            WorkflowRun.lease_owner == self._owner,
            WorkflowRun.lease_expires_at > func.now(),
        )

    def check(self) -> bool:
        """Raise ``LeaseLost`` unless this worker still owns the run. Returns whether to cancel it."""
        with self._engine.connect() as conn:
            row = conn.execute(select(WorkflowRun.cancel_requested).where(*self._is_mine())).one_or_none()
        if row is None:
            raise LeaseLost(str(self.run_id))
        return bool(row.cancel_requested)

    def lock(self, conn: Connection) -> bool:
        """Like ``check``, but also locks the run, so the answer holds until the transaction ends."""
        row = conn.execute(
            select(WorkflowRun.cancel_requested).where(*self._is_mine()).with_for_update()
        ).one_or_none()
        if row is None:
            raise LeaseLost(str(self.run_id))
        return bool(row.cancel_requested)

    def release(self, conn: Connection, status: RunStatus, **changes: Any) -> None:
        """Give up the lease and move the run to its next status, in the caller's transaction."""
        updated = conn.execute(
            update(WorkflowRun)
            .where(*self._is_mine())
            .values(
                status=status,
                lease_owner=None,
                lease_expires_at=None,
                active_ms=WorkflowRun.active_ms + self._take_elapsed_ms(),
                **changes,
            )
            .returning(WorkflowRun.id)
        ).one_or_none()
        if updated is None:
            raise LeaseLost(str(self.run_id))

    def renew(self) -> bool:
        """Extend the lease. False if it is gone."""
        with self._engine.begin() as conn:
            row = conn.execute(
                update(WorkflowRun)
                .where(*self._is_mine())
                .values(
                    lease_expires_at=func.now() + timedelta(seconds=self._ttl_s),
                    active_ms=WorkflowRun.active_ms + self._take_elapsed_ms(),
                )
                .returning(WorkflowRun.id)
            ).one_or_none()
        return row is not None

    def _take_elapsed_ms(self) -> int:
        with self._clock_lock:
            now = time.monotonic()
            elapsed = round((now - self._accounted_until) * 1000)
            self._accounted_until = now
        return elapsed

    def _beat(self) -> None:
        while not self._stop.wait(self._heartbeat_s):
            try:
                if not self.renew():
                    return  # the worker finds out at its next check
            except SQLAlchemyError:  # keep trying: the lease survives a short database outage
                log.warning("heartbeat of run %s failed", self.run_id, exc_info=True)
