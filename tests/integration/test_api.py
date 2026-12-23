"""The API on a real Uvicorn server, Postgres, and Redis."""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
import uvicorn
from sqlalchemy import func, select, update

from maw.api.keys import create_key
from maw.api.main import create_app
from maw.api.services import Services, create_services
from maw.db.models import ApiKey, Approval, RunEventRow, WorkflowRun, Workspace
from maw.runtime.events import EventLog, channel
from maw.runtime.runner import Outcome
from maw.schemas.enums import ApiKeyRole, RunStatus
from maw.schemas.events import NodeStarted, RunEvent, RunStatusChanged
from maw.schemas.review import Review
from maw.settings import Settings
from tests.integration.conftest import World
from tests.integration.rules import lines, rule_agents
from tests.unit.graph.harness import reviews


class RecordingQueue:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def start(self, run_id: UUID) -> None:
        self.calls.append(("start", str(run_id)))

    def resume(self, run_id: UUID, approval_id: UUID) -> None:
        self.calls.append(("resume", str(run_id), str(approval_id)))


@contextmanager
def serve(settings: Settings, services: Callable[[Settings], Services]) -> Iterator[str]:
    listener = socket.create_server(("127.0.0.1", 0))
    config = uvicorn.Config(
        create_app(settings, services=services),
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, args=([listener],))
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "the server did not start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture(scope="module")
def queue() -> RecordingQueue:
    return RecordingQueue()


@pytest.fixture(scope="module")
def url(settings: Settings, queue: RecordingQueue) -> Iterator[str]:
    def services(settings: Settings) -> Services:
        return Services(**{**vars(create_services(settings)), "queue": queue})

    with serve(settings, services) as url:
        yield url


class Clients:
    """HTTP clients with keys for one workspace."""

    def __init__(self, world: World, url: str) -> None:
        self._world = world
        self._url = url
        self._open: list[httpx.Client] = []

    def make(self, role: str, workspace: str = "main") -> httpx.Client:
        key = create_key(self._world.engine, workspace=workspace, role=ApiKeyRole(role), label="test")
        client = httpx.Client(base_url=self._url, headers={"Authorization": f"Bearer {key}"}, timeout=20)
        self._open.append(client)
        return client

    def close(self) -> None:
        for client in self._open:
            client.close()


@pytest.fixture
def clients(world: World, url: str, queue: RecordingQueue) -> Iterator[Clients]:
    queue.calls.clear()
    clients = Clients(world, url)
    yield clients
    clients.close()


@pytest.fixture
def submitter(clients: Clients) -> httpx.Client:
    return clients.make("submitter")


@pytest.fixture
def approver(clients: Clients) -> httpx.Client:
    return clients.make("approver")


def submit(client: httpx.Client, goal: str = "The goal") -> UUID:
    response = client.post("/v1/workflows", json={"goal": goal})
    assert response.status_code == 202, response.text
    return UUID(response.json()["id"])


# --- the whole flow ---


def test_submit_approve_and_finish(
    world: World, submitter: httpx.Client, approver: httpx.Client, queue: RecordingQueue, tmp_path: Path
) -> None:
    run_id = submit(submitter, "risky")
    assert queue.calls == [("start", str(run_id))]
    runner = world.runtime(rule_agents(tmp_path)).runner
    assert runner.start(run_id).outcome is Outcome.PAUSED

    run = submitter.get(f"/v1/workflows/{run_id}").json()
    assert (run["status"], run["tokens_used"] > 0) == ("awaiting_approval", True)
    (approval,) = submitter.get("/v1/approvals").json()["items"]
    assert approval["id"] == run["pending_approval_id"]
    assert approval["payload"]["args"] == {"query": "hello"}

    approve = f"/v1/approvals/{approval['id']}/approve"
    assert submitter.post(approve).status_code == 403
    assert world.pending(run_id)  # and nothing changed
    decided = approver.post(approve, json={"feedback": "go"})
    assert (decided.status_code, decided.json()["status"]) == (200, "approved")
    assert queue.calls[-1] == ("resume", str(run_id), approval["id"])
    assert runner.resume(run_id, UUID(approval["id"])).outcome is Outcome.FINISHED

    run = submitter.get(f"/v1/workflows/{run_id}").json()
    assert (run["status"], run["final_output"], run["pending_approval_id"]) == ("succeeded", "Done", None)
    assert submitter.get("/v1/approvals").json()["items"] == []
    (stored,) = world.rows(Approval, run_id)
    assert stored.decided_by is not None


# --- auth and workspaces ---


def test_unknown_and_revoked_keys(world: World, url: str, submitter: httpx.Client) -> None:
    unknown = httpx.get(f"{url}/v1/workflows", headers={"Authorization": "Bearer maw_unknown"})
    assert unknown.status_code == 401
    assert submitter.get("/v1/workflows").status_code == 200
    with world.engine.begin() as conn:
        conn.execute(update(ApiKey).values(revoked_at=func.now()))
    revoked = submitter.get("/v1/workflows")
    assert revoked.status_code == 401
    assert revoked.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_only_the_hash_of_a_key_is_stored(world: World) -> None:
    key = create_key(world.engine, workspace="w", role=ApiKeyRole.SUBMITTER, label="l")
    with world.engine.connect() as conn:
        row = conn.execute(select(ApiKey.__table__)).one()
    assert key not in str(row)
    assert key.encode() not in row.key_hash


def test_other_workspaces_look_empty(
    world: World, clients: Clients, submitter: httpx.Client, tmp_path: Path, queue: RecordingQueue
) -> None:
    run_id = submit(submitter, "risky")
    world.runtime(rule_agents(tmp_path)).runner.start(run_id)
    approval_id = world.pending(run_id).id
    queue.calls.clear()

    stranger = clients.make("approver", workspace="other")
    assert stranger.get("/v1/workflows").json()["items"] == []
    assert stranger.get("/v1/approvals").json()["items"] == []
    for method, path in [
        ("GET", f"/v1/workflows/{run_id}"),
        ("GET", f"/v1/workflows/{run_id}/events"),
        ("POST", f"/v1/workflows/{run_id}/cancel"),
        ("POST", f"/v1/approvals/{approval_id}/approve"),
        ("POST", f"/v1/approvals/{approval_id}/reject"),
    ]:
        assert stranger.request(method, path).status_code == 404, path
    assert world.run(run_id).status == "awaiting_approval"
    assert world.pending(run_id).id == approval_id
    assert queue.calls == []


# --- submitting ---


def test_the_same_idempotency_key_returns_the_first_run(
    world: World, submitter: httpx.Client, queue: RecordingQueue
) -> None:
    headers = {"Idempotency-Key": "k1"}
    first = submitter.post("/v1/workflows", json={"goal": "A"}, headers=headers)
    again = submitter.post("/v1/workflows", json={"goal": "A", "limits": None}, headers=headers)
    assert (first.status_code, again.status_code) == (202, 200)
    assert first.json() == again.json()
    assert first.headers["Location"] == again.headers["Location"] == f"/v1/workflows/{first.json()['id']}"

    changed = submitter.post("/v1/workflows", json={"goal": "B"}, headers=headers)
    assert (changed.status_code, changed.json()["error"]["code"]) == (409, "idempotency_conflict")
    assert len(queue.calls) == 1
    assert len(submitter.get("/v1/workflows").json()["items"]) == 1


def test_simultaneous_submissions_create_one_run(submitter: httpx.Client, queue: RecordingQueue) -> None:
    def send(_: int) -> httpx.Response:
        return submitter.post("/v1/workflows", json={"goal": "A"}, headers={"Idempotency-Key": "k"})

    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(send, range(8)))
    assert sorted(r.status_code for r in responses) == [200] * 7 + [202]
    assert len({r.json()["id"] for r in responses}) == 1
    assert len(queue.calls) == 1


def test_idempotency_keys_belong_to_a_workspace(clients: Clients, submitter: httpx.Client) -> None:
    headers = {"Idempotency-Key": "k"}
    other = clients.make("submitter", workspace="other")
    ids = {
        c.post("/v1/workflows", json={"goal": "A"}, headers=headers).json()["id"] for c in (submitter, other)
    }
    assert len(ids) == 2


def test_limits_can_be_lowered_but_not_raised(submitter: httpx.Client) -> None:
    limits = {"max_steps": 5, "max_tokens": 2_000_000}
    run = submitter.post("/v1/workflows", json={"goal": "A", "limits": limits}).json()
    assert (run["limits"]["max_steps"], run["limits"]["max_tokens"]) == (5, 100_000)


def test_listing_pages_and_filters(world: World, submitter: httpx.Client) -> None:
    ids = [str(submit(submitter)) for _ in range(5)]
    seen: list[str] = []
    params: dict[str, str] = {"limit": "2"}
    while True:
        page = submitter.get("/v1/workflows", params=params).json()
        seen += [item["id"] for item in page["items"]]
        if page["next_cursor"] is None:
            break
        params["before"] = page["next_cursor"]
    assert seen == ids[::-1]
    world.set(WorkflowRun, UUID(ids[0]), status="failed")
    failed = submitter.get("/v1/workflows", params={"status": "failed"}).json()["items"]
    assert [item["id"] for item in failed] == [ids[0]]


# --- deciding ---


def paused_run(world: World, client: httpx.Client, directory: Path) -> tuple[UUID, UUID]:
    run_id = submit(client, "risky")
    world.runtime(rule_agents(directory)).runner.start(run_id)
    return run_id, world.pending(run_id).id


def test_a_second_decision_gets_409(
    world: World, approver: httpx.Client, queue: RecordingQueue, tmp_path: Path
) -> None:
    _, approval_id = paused_run(world, approver, tmp_path)
    queue.calls.clear()

    def decide(action: str) -> int:
        return approver.post(f"/v1/approvals/{approval_id}/{action}").status_code

    with ThreadPoolExecutor(8) as pool:
        codes = sorted(pool.map(decide, ["approve", "reject"] * 4))
    assert codes == [200] + [409] * 7
    assert len(queue.calls) == 1
    late = approver.post(f"/v1/approvals/{approval_id}/approve")
    assert late.json()["error"]["code"] == "approval_closed"


def test_rejecting_with_feedback(world: World, approver: httpx.Client, tmp_path: Path) -> None:
    run_id, approval_id = paused_run(world, approver, tmp_path)
    response = approver.post(f"/v1/approvals/{approval_id}/reject", json={"feedback": "No\0pe"})
    assert (response.json()["status"], response.json()["feedback"]) == ("rejected", "Nope")
    world.runtime(rule_agents(tmp_path)).runner.resume(run_id, approval_id)
    assert world.run(run_id).status == "succeeded"
    assert lines(tmp_path, "sent") == []
    rejected = approver.get("/v1/approvals", params={"status": "rejected", "run_id": str(run_id)}).json()
    assert [item["id"] for item in rejected["items"]] == [str(approval_id)]


def test_review_approvals_can_be_listed(world: World, approver: httpx.Client) -> None:
    """Their payload contains a model that only parses from JSON."""
    run_id = submit(approver)
    parsed = Review.model_validate_json(reviews(confidence=0.2).message.tool_calls[0].arguments_json)
    payload = {
        "kind": "review",
        "task_id": "t1",
        "revision": 0,
        "output": "text",
        "review": parsed.model_dump(mode="json"),
    }
    with world.engine.begin() as conn:
        conn.execute(
            Approval.__table__.insert().values(  # type: ignore[attr-defined]
                run_id=run_id,
                kind="review",
                dedupe_key="d",
                interrupt_id="i",
                payload=payload,
                expires_at=func.now(),
            )
        )
    (item,) = approver.get("/v1/approvals").json()["items"]
    assert item["payload"] == payload


# --- cancelling ---


def test_cancelling_a_paused_run(world: World, approver: httpx.Client, tmp_path: Path) -> None:
    run_id, approval_id = paused_run(world, approver, tmp_path)
    for _ in range(2):  # the second time changes nothing
        response = approver.post(f"/v1/workflows/{run_id}/cancel")
        assert (response.status_code, response.json()["status"]) == (202, "cancelled")
        assert response.json()["pending_approval_id"] is None
    assert approver.post(f"/v1/approvals/{approval_id}/approve").status_code == 409
    assert [a.status for a in world.rows(Approval, run_id)] == ["superseded"]


def test_cancelling_a_running_run_asks_its_worker(world: World, submitter: httpx.Client) -> None:
    run_id = submit(submitter)
    world.set(WorkflowRun, run_id, status="running")
    response = submitter.post(f"/v1/workflows/{run_id}/cancel")
    assert (response.status_code, response.json()["status"]) == (202, "running")
    assert world.run(run_id).cancel_requested


def test_cancelling_a_finished_run(world: World, submitter: httpx.Client) -> None:
    run_id = submit(submitter)
    world.set(WorkflowRun, run_id, status="succeeded")
    response = submitter.post(f"/v1/workflows/{run_id}/cancel")
    assert (response.status_code, response.json()["error"]["code"]) == (409, "already_finished")


# --- events ---


class Stream:
    """Reads a stream in a thread until it ends."""

    def __init__(self, client: httpx.Client, run_id: UUID, after: int | None = None) -> None:
        self.events: list[RunEvent] = []
        self.ids: list[int] = []
        self._thread = threading.Thread(target=self._read, args=(client, run_id, after), daemon=True)
        self._thread.start()

    def _read(self, client: httpx.Client, run_id: UUID, after: int | None) -> None:
        headers = {} if after is None else {"Last-Event-ID": str(after)}
        with client.stream("GET", f"/v1/workflows/{run_id}/events", headers=headers) as response:
            assert response.headers["Content-Type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("id: "):
                    self.ids.append(int(line[4:]))
                elif line.startswith("data: "):
                    self.events.append(RunEvent.model_validate_json(line[6:]))

    def wait_for(self, count: int) -> None:
        wait_until(lambda: len(self.events) >= count)

    def join(self) -> None:
        self._thread.join(20)
        assert not self._thread.is_alive(), "the stream did not end"


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def emit(events: EventLog, run_id: UUID, count: int = 1, *, final: bool = False) -> None:
    for i in range(count):
        with events.transaction() as tx:
            tx.emit(run_id, NodeStarted(node="planner", step=i))
    if final:
        with events.transaction() as tx:
            tx.emit(run_id, RunStatusChanged(status=RunStatus.SUCCEEDED))


def test_stream_replays_then_follows_a_real_run(
    world: World, submitter: httpx.Client, tmp_path: Path
) -> None:
    run_id = submit(submitter)
    live = Stream(submitter, run_id)
    live.wait_for(1)  # the "queued" event was replayed
    world.runtime(rule_agents(tmp_path)).runner.start(run_id)
    live.join()
    stored = sorted(world.rows(RunEventRow, run_id), key=lambda row: row.seq)
    assert live.ids == [row.seq for row in stored] == list(range(1, len(stored) + 1))
    assert [e.data.type for e in live.events] == [row.type for row in stored]
    assert [e.data.model_dump(mode="json") for e in live.events] == [row.data for row in stored]

    resumed = Stream(submitter, run_id, after=3)
    resumed.join()
    assert resumed.events == live.events[3:]
    done = submitter.get(f"/v1/workflows/{run_id}/events", headers={"Last-Event-ID": str(live.ids[-1])})
    assert done.status_code == 204


def test_many_readers_joining_during_a_burst_see_every_event_once(
    world: World, submitter: httpx.Client, tmp_path: Path
) -> None:
    run_id = submit(submitter)
    events = world.runtime(rule_agents(tmp_path)).events
    writer = threading.Thread(target=emit, args=(events, run_id, 600), kwargs={"final": True})
    writer.start()
    streams = []
    for _ in range(8):  # each joins at a different point between replay and live
        streams.append(Stream(submitter, run_id))
        time.sleep(0.05)
    writer.join()
    for stream in streams:
        stream.join()
        assert stream.ids == list(range(1, 603))


def test_published_duplicates_and_lost_messages(
    world: World, submitter: httpx.Client, tmp_path: Path
) -> None:
    run_id = submit(submitter)
    runtime = world.runtime(rule_agents(tmp_path))
    live = Stream(submitter, run_id)
    live.wait_for(1)
    emit(runtime.events, run_id)
    live.wait_for(2)
    runtime.redis.publish(channel(run_id), live.events[1].model_dump_json())  # again

    class Silent:
        def publish(self, event: RunEvent) -> None: ...

    emit(EventLog(world.engine, Silent()), run_id, 3)  # stored, but never published
    emit(runtime.events, run_id, final=True)
    live.join()
    assert live.ids == [1, 2, 3, 4, 5, 6, 7]


def test_a_disconnected_client_leaves_no_subscription(
    world: World, submitter: httpx.Client, tmp_path: Path
) -> None:
    run_id = submit(submitter)
    redis = world.runtime(rule_agents(tmp_path)).redis

    def subscribers() -> int:
        return int(redis.pubsub_numsub(channel(run_id))[0][1])

    with submitter.stream("GET", f"/v1/workflows/{run_id}/events") as response:
        received = response.iter_lines()  # keep it: httpx disconnects when the iterator is discarded
        next(received)
        wait_until(lambda: subscribers() == 1)
    wait_until(lambda: subscribers() == 0)


def test_clients_that_disconnect_at_once_do_not_use_up_connections(
    world: World, submitter: httpx.Client, tmp_path: Path
) -> None:
    run_id = submit(submitter)
    redis = world.runtime(rule_agents(tmp_path)).redis
    pool_size = world.settings.db_pool_size + 10  # SQLAlchemy allows 10 extra

    def visit(i: int) -> None:
        with submitter.stream("GET", f"/v1/workflows/{run_id}/events") as response:
            assert response.status_code == 200
            time.sleep(i % 10 / 1000)  # leave at different points, also in the middle of a query

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(visit, range(4 * pool_size)))
    wait_until(lambda: redis.pubsub_numsub(channel(run_id))[0][1] == 0)
    with ThreadPoolExecutor(8) as pool:  # a leaked pool would block these for 30 seconds
        codes = list(pool.map(lambda _: submitter.get("/v1/workflows", timeout=5).status_code, range(40)))
    assert set(codes) == {200}


# --- outages ---


def test_readiness(url: str) -> None:
    response = httpx.get(f"{url}/readyz")
    assert response.json() == {"status": "ok", "checks": {"postgres": "ok", "redis": "ok"}}


def test_without_redis_runs_are_accepted_and_streams_still_work(world: World, tmp_path: Path) -> None:
    settings = world.settings.model_copy(update={"redis_url": "redis://127.0.0.1:1/0"})
    with serve(settings, create_services) as url:  # with the real Celery queue
        clients = Clients(world, url)
        client = clients.make("submitter")
        started = time.monotonic()
        run_id = submit(client)
        assert time.monotonic() - started < 6
        assert world.run(run_id).status == "queued"  # the sweeper will find it
        live = Stream(client, run_id)
        live.wait_for(1)
        emit(world.runtime(rule_agents(tmp_path), redis_url=settings.redis_url).events, run_id, final=True)
        live.join()
        assert live.ids == [1, 2, 3]
        ready = client.get("/readyz")
        assert (ready.status_code, ready.json()["checks"]["redis"]) == (503, "unavailable")
        clients.close()


def test_the_real_process_and_the_key_command(world: World, child_env: dict[str, str]) -> None:
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    env = child_env | {"MAW_API_PORT": str(port)}
    name = str(uuid4())
    command = ["-m", "maw.api.keys", "--workspace", name, "--role", "submitter", "--label", "cli"]
    key = subprocess.run(
        [sys.executable, *command], env=env, capture_output=True, text=True, check=True
    ).stdout
    server = subprocess.Popen(
        [sys.executable, "-m", "maw.api.main"], env=env, stderr=subprocess.PIPE, text=True
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:

            def up() -> bool:
                try:
                    return client.get("/healthz").status_code == 200
                except httpx.ConnectError:
                    return False

            wait_until(up)
            client.headers["Authorization"] = f"Bearer {key.strip()}"
            run_id = submit(client, "private goal")
    finally:
        server.terminate()
        _, log = server.communicate(timeout=15)
    with world.engine.connect() as conn:
        query = select(Workspace.name).join(WorkflowRun).where(WorkflowRun.id == run_id)
        assert conn.scalar(query) == name
    entries = [line for line in log.splitlines() if '"path": "/v1/workflows"' in line]
    assert len(entries) == 1
    assert key.strip() not in log
    assert "private goal" not in log
