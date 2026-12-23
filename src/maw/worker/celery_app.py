"""Celery configuration. Run with ``celery -A maw.worker.celery_app worker``."""

from __future__ import annotations

from celery import Celery

from maw.settings import Settings, get_settings

SWEEP_INTERVAL_S = 30
INDEX_INTERVAL_S = 60


def create_app(settings: Settings) -> Celery:
    # A backstop for a node that hangs: the process is killed, and the sweeper recovers the run.
    time_limit = settings.limits.max_active_seconds + 300
    app = Celery("maw", broker=settings.redis_url, backend=settings.redis_url, include=["maw.worker.tasks"])
    app.conf.update(
        # Acknowledge after the work, so a message whose worker died is delivered again. Tasks are idempotent.
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        task_time_limit=time_limit,
        # Redis redelivers messages that stay unacknowledged this long, so it must exceed the longest task.
        broker_transport_options={"visibility_timeout": time_limit + 600},
        broker_connection_retry_on_startup=True,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        result_expires=3_600,
        beat_schedule={
            "sweep": {
                "task": "maw.sweep",
                "schedule": SWEEP_INTERVAL_S,
                "options": {"expires": SWEEP_INTERVAL_S},  # do not pile up while no worker is running
            },
            "index-memories": {
                "task": "maw.index_memories",
                "schedule": INDEX_INTERVAL_S,
                "options": {"expires": INDEX_INTERVAL_S},
            },
        },
    )
    return app


app = create_app(get_settings())
