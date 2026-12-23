"""Run one workflow end to end with scripted agents: submit, pause for approval, decide, resume, finish.

No API keys and no model calls. The API, Celery worker, Postgres, Redis, and tools are real.

``make demo`` provides temporary servers. Otherwise set MAW_DATABASE_URL and MAW_REDIS_URL (migrated), or use
``--running`` with an API and a ``maw.demo.worker`` that are already up.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import httpx

from maw.api.keys import create_key
from maw.db.session import create_sync_engine
from maw.demo.agents import GOAL, PLAN_SUMMARY, REPORT_PATH
from maw.schemas.api import WorkflowDetail
from maw.schemas.approval import ReviewApproval
from maw.schemas.enums import ApiKeyRole, RunStatus
from maw.schemas.events import (
    ApprovalResolved,
    MemoryRetrieved,
    PlanCreated,
    ReviewCompleted,
    RunEvent,
    RunStatusChanged,
    ToolFinished,
    ToolStarted,
)
from maw.settings import get_settings
from maw.ui.client import ApiClient, ApiError

ROOT = Path(__file__).resolve().parents[1]
START_TIMEOUT_S = 60
RUN_TIMEOUT_S = 180


class DemoError(Exception):
    """The message explains what to do."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a scripted workflow end to end. Needs no API keys.")
    parser.add_argument("--ask", action="store_true", help="decide the approval yourself")
    parser.add_argument(
        "--running", action="store_true", help="use the API at MAW_API_URL and its demo worker"
    )
    args = parser.parse_args()
    try:
        if args.running:
            run_workflow(get_settings().api_url, ask=args.ask, files=None)
        else:
            with tempfile.TemporaryDirectory(prefix="maw-demo-") as folder, services(Path(folder)) as url:
                run_workflow(url, ask=args.ask, files=Path(folder) / "files")
    except (DemoError, ApiError) as exc:
        sys.exit(f"\nThe demo failed: {exc}")


@contextmanager
def services(folder: Path) -> Iterator[str]:
    """An API and a worker with scripted agents, stopped on exit."""
    port = _free_port()
    env = os.environ | {
        "MAW_ENV": "dev",
        "MAW_API_HOST": "127.0.0.1",
        "MAW_API_PORT": str(port),
        "MAW_WORKSPACE_FILES_DIR": str(folder / "files"),
    }
    worker = ["celery", "-A", "maw.demo.worker", "worker", "--concurrency", "2", "--loglevel", "INFO"]
    commands = {"api": ["maw.api.main"], "worker": worker}
    processes: dict[str, subprocess.Popen[bytes]] = {}
    url = f"http://127.0.0.1:{port}"
    print("Starting the API and a worker with scripted agents ...", flush=True)
    try:
        for name, command in commands.items():
            with (folder / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    [sys.executable, "-m", *command], cwd=ROOT, env=env, stdout=log, stderr=log
                )
        _wait_until_ready(url, folder / "worker.log", processes)
        yield url
    except BaseException:
        for name in commands:
            log_file = folder / f"{name}.log"
            if log_file.exists():
                print(f"\n--- end of the {name} log ---\n{log_file.read_text()[-3_000:]}", file=sys.stderr)
        raise
    finally:
        for process in processes.values():
            process.terminate()
        for process in processes.values():
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _wait_until_ready(url: str, worker_log: Path, processes: dict[str, subprocess.Popen[bytes]]) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while True:
        for name, process in processes.items():
            if process.poll() is not None:
                raise DemoError(f"the {name} stopped while starting (see its log above)")
        try:
            ready = httpx.get(f"{url}/readyz", timeout=5).is_success
        except httpx.HTTPError:
            ready = False
        if ready and " ready." in worker_log.read_text():
            return
        if time.monotonic() > deadline:
            raise DemoError("Postgres, Redis, the API, or the worker is not ready (see the logs above)")
        time.sleep(0.2)


def run_workflow(url: str, *, ask: bool, files: Path | None) -> None:
    engine = create_sync_engine(get_settings())
    submitter, approver = (
        ApiClient(url, create_key(engine, workspace="demo", role=role, label="run_demo"))
        for role in (ApiKeyRole.SUBMITTER, ApiKeyRole.APPROVER)
    )
    engine.dispose()

    run = submitter.submit(GOAL, idempotency_key=str(uuid4()))
    print(f"\nGoal: {run.goal}\nRun:  {run.id}\n", flush=True)
    seq = follow(submitter, run.id, 0)

    paused = submitter.run(run.id)
    if paused.status is not RunStatus.AWAITING_APPROVAL:
        raise DemoError(f"expected a pause for approval, but the run is {paused.status}: {paused.error}")
    if saved := _reports(files):
        raise DemoError(f"the tool ran before it was approved: {saved}")
    decide(submitter, approver, run.id, ask=ask)
    follow(submitter, run.id, seq)

    finish(submitter.run(run.id), files)


def follow(client: ApiClient, run_id: UUID, seq: int) -> int:
    """Print events as they arrive, until the run ends or waits for a person. Returns the last ``seq``."""
    deadline = time.monotonic() + RUN_TIMEOUT_S
    while time.monotonic() < deadline:
        for event in client.events(run_id, seq):
            seq = event.seq
            if isinstance(event.data, PlanCreated) and event.data.plan.summary != PLAN_SUMMARY:
                client.cancel(run_id)
                raise DemoError("the worker uses real models. Start maw.demo.worker instead. Run cancelled")
            if line := describe(event):
                print(f"  {line}", flush=True)
            if isinstance(event.data, RunStatusChanged) and (
                event.data.status is RunStatus.AWAITING_APPROVAL or event.data.status.is_terminal
            ):
                return seq
    raise DemoError(f"the run made no progress for {RUN_TIMEOUT_S} seconds. Is a worker running?")


def describe(event: RunEvent) -> str | None:
    match event.data:
        case RunStatusChanged(status=status):
            return f"[status]   {status}"
        case MemoryRetrieved(memory_ids=ids) if ids:
            return f"[memory]   recalled from earlier runs: {len(ids)}"
        case PlanCreated(plan=plan):
            return "[plan]     " + " -> ".join(f"{task.id} ({task.worker})" for task in plan.tasks)
        case ToolStarted(tool_name=name, risk=risk):
            return f"[tool]     {name} ({risk})"
        case ToolFinished(status=status, duration_ms=duration):
            return f"[tool]     {status} in {duration} ms"
        case ReviewCompleted(task_id=task, review=review):
            verdict = "approved" if review.all_passed else f"sent back: {review.feedback}"
            return f"[review]   {task} {verdict}"
        case ApprovalResolved(status=status):
            return f"[approval] {status}"
    return None


def decide(submitter: ApiClient, approver: ApiClient, run_id: UUID, *, ask: bool) -> None:
    (approval,) = approver.approvals(run_id).items
    if isinstance(approval.payload, ReviewApproval):
        raise DemoError("expected a tool call to approve")
    print("\nPaused. No worker is held while the run waits for a person.")
    print(f"The agent wants to run {approval.payload.tool_name} with:")
    print(json.dumps(approval.payload.args, indent=2))

    try:
        submitter.decide(approval.id, approved=True, feedback=None)
    except ApiError as exc:
        print(f"\nA submitter key cannot approve it: {exc}")
    else:
        raise DemoError("a submitter key was able to approve")

    approved = True
    if ask:
        approved = input("\nAllow it? [y/N] ").strip().lower() in ("y", "yes")
    approver.decide(approval.id, approved=approved, feedback=None)
    print(f"An approver key {'approved' if approved else 'rejected'} it. Resuming from the checkpoint.\n")


def finish(run: WorkflowDetail, files: Path | None) -> None:
    if run.status is not RunStatus.SUCCEEDED:
        raise DemoError(f"the run ended as {run.status}: {run.error}")
    print(f"\nResult:\n\n{run.final_output}\n")
    for report in _reports(files):
        print(f"{REPORT_PATH}, as the tool wrote it:\n\n{report.read_text()}")


def _reports(files: Path | None) -> list[Path]:
    return list(files.glob(f"*/{REPORT_PATH}")) if files else []


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


if __name__ == "__main__":
    main()
