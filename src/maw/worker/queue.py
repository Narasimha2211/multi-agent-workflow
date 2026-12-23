"""Enqueues tasks by name, so the API does not have to import the workers' code."""

from __future__ import annotations

from uuid import UUID

from celery import Celery


class CeleryQueue:
    """Implements ``sweeper.Queue``. Always call it after the database transaction has committed."""

    def __init__(self, app: Celery) -> None:
        self._app = app

    def start(self, run_id: UUID, *, delay_s: float = 0) -> None:
        self._send("maw.start_run", run_id, delay_s=delay_s)

    def resume(self, run_id: UUID, approval_id: UUID) -> None:
        self._send("maw.resume_run", run_id, approval_id)

    def recover(self, run_id: UUID) -> None:
        self._send("maw.recover_run", run_id)

    def _send(self, name: str, *ids: UUID, delay_s: float = 0) -> None:
        # Results are for tests and debugging. The database holds the outcome of a run.
        self._app.send_task(name, tuple(map(str, ids)), countdown=delay_s, ignore_result=True)
