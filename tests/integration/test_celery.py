"""A real prefork Celery worker in its own process, on real Redis and Postgres."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from celery import Celery
from sqlalchemy import select

from maw.api.services import create_services
from maw.db.models import Approval, Memory, RunEventRow, WorkflowRun
from maw.worker.celery_app import create_app
from tests.integration.conftest import World, decide
from tests.integration.rules import lines, rule_agents
from tests.integration.test_api import Clients, Stream, serve, submit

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
    decide(events, approval.id, approved=True)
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


@pytest.mark.usefixtures("worker")
def test_http_to_worker_and_back(world: World, tmp_path: Path) -> None:
    """Nothing is replaced except the models: HTTP, Celery, Redis, and Postgres are all real."""
    with serve(world.settings, create_services) as url:
        clients = Clients(world, url)
        client = clients.make("approver")
        run_id = submit(client, "risky")
        live = Stream(client, run_id)
        wait_for(lambda: bool(client.get("/v1/approvals").json()["items"]))
        (approval,) = client.get("/v1/approvals").json()["items"]
        assert client.post(f"/v1/approvals/{approval['id']}/approve").status_code == 200
        live.join()
        assert client.get(f"/v1/workflows/{run_id}").json()["status"] == "succeeded"
        assert live.ids == list(range(1, world.run(run_id).last_event_seq + 1))
        assert len(lines(tmp_path, "sent")) == 1
        clients.close()


@pytest.mark.usefixtures("worker", "chroma_url")
def test_workers_remember_across_runs(world: World, client: Celery) -> None:
    """Real Celery, Chroma, and Postgres. The embeddings are fake, so words must match."""
    first = world.create_run("note-this about the launch date")
    client.send_task("maw.start_run", (str(first),)).get(timeout=20)
    workspace = world.run(first).workspace_id
    with world.engine.connect() as conn:
        (saved,) = conn.execute(select(Memory.id, Memory.indexed_at).where(Memory.workspace_id == workspace))
    assert saved.indexed_at is not None

    second = world.create_run("announce the launch date")
    world.set(WorkflowRun, second, workspace_id=workspace)
    client.send_task("maw.start_run", (str(second),)).get(timeout=20)
    (event,) = [row for row in world.rows(RunEventRow, second) if row.type == "memory.retrieved"]
    assert event.data["memory_ids"] == [str(saved.id)]

    world.set(Memory, saved.id, indexed_at=None)
    client.send_task("maw.index_memories")

    def indexed() -> bool:
        with world.engine.connect() as conn:
            return conn.scalar(select(Memory.indexed_at).where(Memory.id == saved.id)) is not None

    wait_for(indexed)
