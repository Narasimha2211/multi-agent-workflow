"""The real Celery app with rule-based agents. Run with ``celery -A tests.integration.worker_app worker``."""

from __future__ import annotations

import os
from pathlib import Path

from maw.settings import Settings
from maw.worker import tasks
from maw.worker.celery_app import app
from tests.integration.rules import rule_agents


def _agents(settings: Settings) -> object:
    return rule_agents(Path(os.environ["RULES_DIR"]))


setattr(tasks, "create_agents", _agents)  # noqa: B010 - replaces the real models
# On macOS, pool processes are spawned and import only these modules, not the one named by ``-A``.
app.conf.include = [*app.conf.include, "tests.integration.worker_app"]

__all__ = ["app"]
