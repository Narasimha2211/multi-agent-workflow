"""A real prefork Celery worker in its own process, on real Redis and Postgres."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from celery import Celery

from maw.db.models import Approval
from maw.runtime import approvals
from maw.worker.celery_app import create_app
from tests.integration.conftest import World
from tests.integration.rules import lines, rule_agents

ROOT = Path(__file__).parents[2]


def wait_for(condition: Callable[[], bool], timeout_s: float = 20) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


@pytest.fixture
def client(world: World) -> Celery:
    return create_app(world.settings)


@pytest.fixture
def worker(client: Celery, child_env: dict[str, str], tmp_path: Path) -> Iterator[None]:
    log = tmp_path / "worker.log"
    command = [
        *(sys.executable, "-m", "celery", "-A", "tests.integration.worker_app", "worker"),
        *("--concurrency", "2", "--loglevel", "INFO"),
    ]
    with log.open("w") as output:
        process = subprocess.Popen(
            command, cwd=ROOT, env=child_env | {"RULES_DIR": str(tmp_path)}, stdout=output, stderr=output
        )
    try:
        wait_for(lambda: " ready." in log.read_text() or process.poll() is not None)
        assert process.poll() is None, log.read_text()
        yield
    finally:
        process.terminate()
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()
        print(log.read_text())  # shown by pytest if the test failed


@pytest.mark.usefixtures("worker")
def test_approval_flow_with_duplicate_messages(world: World, client: Celery, tmp_path: Path) -> None:
    run_id = world.create_run("risky")
    results = [client.send_task("maw.start_run", (str(run_id),)) for _ in range(3)]
    assert sorted(r.get(timeout=20) for r in results) == ["paused", "skipped", "skipped"]

    approval = world.pending(run_id)
    events = world.runtime(rule_agents(tmp_path)).events
    approvals.decide(events, approval.id, approved=True)
    args = (str(run_id), str(approval.id))
    results = [client.send_task("maw.resume_run", args) for _ in range(3)]
    assert sorted(r.get(timeout=20) for r in results) == ["finished", "skipped", "skipped"]

    assert (world.run(run_id).status, world.run(run_id).final_output) == ("succeeded", "Done")
    assert len(lines(tmp_path, "sent")) == 1


@pytest.mark.usefixtures("worker")
def test_killed_worker_process_is_recovered_by_the_sweeper(
    world: World, client: Celery, tmp_path: Path
) -> None:
    run_id = world.create_run("crash-llm")
    client.send_task("maw.start_run", (str(run_id),))
    wait_for((tmp_path / "crashed").exists)
    assert world.run(run_id).status == "running"

    def swept() -> bool:  # what beat does every 30 seconds
        client.send_task("maw.sweep")
        time.sleep(0.5)
        return world.run(run_id).status == "succeeded"

    wait_for(swept)  # after the 5 second lease runs out
    assert lines(tmp_path, "llm_calls").count("submit_plan") == 1
    assert world.rows(Approval, run_id) == []
    assert world.run(run_id).lease_epoch == 2
