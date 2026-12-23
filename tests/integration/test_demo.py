"""``scripts/run_demo.py`` as a user runs it: its own API and Celery worker, with scripted agents."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from maw.db.models import Approval, LLMCall, ToolExecution, WorkflowRun
from tests.integration.conftest import World

ROOT = Path(__file__).parents[2]


def run_demo(env: dict[str, str], *args: str, answer: str = "") -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "scripts/run_demo.py", *args]
    return subprocess.run(
        command, cwd=ROOT, env=env, input=answer, capture_output=True, text=True, timeout=100, check=False
    )


@pytest.mark.parametrize("approve", [True, False])
def test_the_demo(world: World, child_env: dict[str, str], approve: bool) -> None:
    done = run_demo(child_env) if approve else run_demo(child_env, "--ask", answer="n\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "A submitter key cannot approve it" in done.stdout
    assert "summarize sent back" in done.stdout
    assert "It costs $420 a year and Basic costs $438" in done.stdout
    assert ("as the tool wrote it" in done.stdout) is approve

    with world.engine.connect() as conn:
        (run_id,) = conn.execute(WorkflowRun.__table__.select()).scalars()
    (approval,) = world.rows(Approval, run_id)
    assert approval.status == ("approved" if approve else "rejected")
    tools = sorted(row.tool_name for row in world.rows(ToolExecution, run_id))
    assert tools == ["calculator", "calculator"] + ["write_file"] * approve
    assert {row.model_requested for row in world.rows(LLMCall, run_id)} == {"scripted-demo"}


def test_a_worker_that_cannot_start_is_reported(child_env: dict[str, str]) -> None:
    done = run_demo(child_env | {"MAW_CONFIDENCE_THRESHOLD": "7"})
    assert done.returncode != 0
    assert "confidence_threshold" in done.stderr


def test_the_demo_worker_refuses_production(child_env: dict[str, str]) -> None:
    command = [sys.executable, "-c", "import maw.demo.worker"]
    env = child_env | {"MAW_ENV": "prod"}
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "must not run with MAW_ENV=prod" in done.stderr
