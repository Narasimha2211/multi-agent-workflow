"""The normal Celery app with scripted agents. Run with ``celery -A maw.demo.worker worker``."""

from __future__ import annotations

from maw.demo.agents import demo_agents
from maw.settings import get_settings
from maw.worker import tasks
from maw.worker.celery_app import app

if get_settings().env == "prod":
    raise RuntimeError("the scripted demo agents must not run with MAW_ENV=prod")

tasks.create_agents = demo_agents  # type: ignore[attr-defined]  # replaces the real models
# On macOS, pool processes are spawned and import only these modules, not the one named by ``-A``.
app.conf.include = [*app.conf.include, "maw.demo.worker"]

__all__ = ["app"]
