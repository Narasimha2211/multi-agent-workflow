"""Celery tasks. They carry IDs only and may run any number of times: see ``runtime.runner``."""

from __future__ import annotations

import os
from uuid import UUID

from celery.signals import worker_process_shutdown

from maw.runtime.container import Runtime, create_agents, create_runtime
from maw.runtime.runner import Outcome, RunResult
from maw.settings import get_settings
from maw.worker import sweeper
from maw.worker.celery_app import app

_runtime: tuple[int, Runtime] | None = None


def get_runtime() -> Runtime:
    """One runtime per process. Built on first use, because connections must not be shared across a fork."""
    global _runtime
    if _runtime is None or _runtime[0] != os.getpid():
        settings = get_settings()
        _runtime = (os.getpid(), create_runtime(settings, create_agents(settings)))
    return _runtime[1]


@worker_process_shutdown.connect
def _close_runtime(**_: object) -> None:
    global _runtime
    if _runtime is not None and _runtime[0] == os.getpid():
        _runtime[1].close()
    _runtime = None


class CeleryQueue:
    """Implements ``sweeper.Queue``. Always call it after the database transaction has committed."""

    def start(self, run_id: UUID, *, delay_s: float = 0) -> None:
        start_run.apply_async((str(run_id),), countdown=delay_s)

    def resume(self, run_id: UUID, approval_id: UUID) -> None:
        resume_run.apply_async((str(run_id), str(approval_id)))

    def recover(self, run_id: UUID) -> None:
        recover_run.apply_async((str(run_id),))


def _handle(run_id: UUID, result: RunResult) -> str:
    if result.outcome is Outcome.RETRY:
        # One second of slack, because the database clock decides whether the backoff is over.
        CeleryQueue().start(run_id, delay_s=(result.retry_in_s or 0) + 1)
    return result.outcome.value


@app.task(name="maw.start_run")
def start_run(run_id: str) -> str:
    return _handle(UUID(run_id), get_runtime().runner.start(UUID(run_id)))


@app.task(name="maw.resume_run")
def resume_run(run_id: str, approval_id: str) -> str:
    return _handle(UUID(run_id), get_runtime().runner.resume(UUID(run_id), UUID(approval_id)))


@app.task(name="maw.recover_run")
def recover_run(run_id: str) -> str:
    return _handle(UUID(run_id), get_runtime().runner.recover(UUID(run_id)))


@app.task(name="maw.sweep", ignore_result=True)
def sweep() -> None:
    runtime = get_runtime()
    sweeper.sweep(runtime.engine, runtime.events, CeleryQueue())
