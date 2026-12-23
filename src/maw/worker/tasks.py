"""Celery tasks. They carry IDs only and may run any number of times: see ``runtime.runner``."""

from __future__ import annotations

import logging
import os
from uuid import UUID

from celery.signals import worker_process_shutdown

from maw.runtime.container import Runtime, create_agents, create_runtime
from maw.runtime.runner import Outcome, RunResult
from maw.settings import get_settings
from maw.worker import sweeper
from maw.worker.celery_app import app
from maw.worker.queue import CeleryQueue

log = logging.getLogger(__name__)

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


queue = CeleryQueue(app)


def _handle(run_id: UUID, result: RunResult) -> str:
    if result.outcome is Outcome.RETRY:
        # One second of slack, because the database clock decides whether the backoff is over.
        queue.start(run_id, delay_s=(result.retry_in_s or 0) + 1)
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
    sweeper.sweep(runtime.engine, runtime.events, queue)


@app.task(name="maw.index_memories", ignore_result=True)
def index_memories() -> None:
    try:
        get_runtime().memory.index_pending()
    except Exception:  # Chroma is optional, and the next beat tries again
        log.warning("could not index memories; will retry", exc_info=True)
