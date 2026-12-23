from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
import redis

from maw.jsontext import clean_json, clean_text
from maw.runtime.events import RedisPublisher
from maw.runtime.runner import Outcome, RunResult
from maw.schemas.enums import RunStatus
from maw.schemas.events import RunEvent, RunStatusChanged
from maw.schemas.limits import RunLimits
from maw.settings import Settings
from maw.worker import tasks
from maw.worker.celery_app import app, create_app
from tests.fakes import says
from tests.unit.graph.harness import NO_MEMORIES, Harness, plans, reviews


def test_clean_json_removes_what_postgres_rejects() -> None:
    assert clean_json({"a\0": ["x\0y", 1, None, {"b": "\ud800"}]}) == {"a": ["xy", 1, None, {"b": "?"}]}
    assert clean_text("héllo 👋") == "héllo 👋"


def test_text_with_nul_never_reaches_the_checkpoint() -> None:
    h = Harness(worker=[says("Dra\0ft"), NO_MEMORIES], reviewer=[reviews()])
    assert h.start()["final_output"] == "Draft"


def test_publishing_survives_a_redis_outage(caplog: pytest.LogCaptureFixture) -> None:
    class Down(redis.Redis):
        def publish(self, *_: object, **__: object) -> int:
            raise redis.ConnectionError("down")

    data = RunStatusChanged(status=RunStatus.QUEUED)
    event = RunEvent(run_id=uuid4(), seq=1, created_at=datetime.now(UTC), data=data)
    RedisPublisher(Down()).publish(event)
    assert "could not publish" in caplog.text


# --- limits after a crash ---


def test_tokens_lost_in_a_crash_still_count() -> None:
    h = Harness(planner=[plans()], limits=RunLimits(max_tokens=10_000))
    h.deps = replace(h.deps, lost_tokens=9_500)
    h.restart()
    assert h.start()["outcome"] == "limit_exceeded"
    assert h.planner.requests == []


def test_time_lost_in_a_crash_still_counts() -> None:
    h = Harness(planner=[plans()])
    h.deps = replace(h.deps, lost_seconds=900.0)
    h.restart()
    state = h.start()
    assert "active time" in state["error"]


# --- Celery ---


def test_celery_is_configured_for_safe_redelivery() -> None:
    conf = create_app(Settings()).conf
    assert conf.task_acks_late
    assert conf.task_reject_on_worker_lost
    assert conf.worker_prefetch_multiplier == 1
    assert conf.accept_content == ["json"]
    assert conf.broker_transport_options["visibility_timeout"] > conf.task_time_limit
    assert conf.task_time_limit > Settings().limits.max_active_seconds
    assert conf.beat_schedule["sweep"]["task"] == tasks.sweep.name


def test_a_retry_is_enqueued_after_the_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, tuple[str, ...], float]] = []
    monkeypatch.setattr(
        app, "send_task", lambda name, args, *, countdown, **_: sent.append((name, args, countdown))
    )
    run_id = uuid4()
    assert tasks._handle(run_id, RunResult(Outcome.RETRY, retry_in_s=9.5)) == "retry"
    assert sent == [(tasks.start_run.name, (str(run_id),), 10.5)]
    assert tasks._handle(run_id, RunResult(Outcome.SKIPPED)) == "skipped"
    assert len(sent) == 1


def test_the_queue_uses_the_names_of_real_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(app, "send_task", lambda name, *_, **__: sent.append(name))
    tasks.queue.start(uuid4())
    tasks.queue.resume(uuid4(), uuid4())
    tasks.queue.recover(uuid4())
    assert sent == [tasks.start_run.name, tasks.resume_run.name, tasks.recover_run.name]
