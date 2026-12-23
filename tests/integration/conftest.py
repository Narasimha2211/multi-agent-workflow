"""A migrated Postgres from ``TEST_DATABASE_URL``. Use a throwaway: ``public`` is dropped."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, delete, func, select, text, update
from sqlalchemy.orm import Session

from maw.db.models import Approval, Base, WorkflowRun, Workspace
from maw.graph.state import GRAPH_VERSION
from maw.memory import checkpointer
from maw.memory.base import SharedMemory
from maw.runtime import approvals
from maw.runtime.container import Runtime, create_runtime
from maw.runtime.events import EventLog
from maw.runtime.runner import Agents
from maw.schemas.limits import RunLimits
from maw.settings import Settings
from tests.fakes import NullMemory

ROOT = Path(__file__).parents[2]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if Path(__file__).parent in item.path.parents:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def alembic_config() -> Config:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set (try: make test-pg)")
    config = Config(ROOT / "alembic.ini")
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


@pytest.fixture(scope="session")
def engine(alembic_config: Config) -> Iterator[Engine]:
    engine = create_engine(alembic_config.get_main_option("sqlalchemy.url") or "")
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
        connection.execute(text("DROP SCHEMA IF EXISTS langgraph CASCADE"))
    command.upgrade(alembic_config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """Everything a test writes is rolled back."""
    with Session(engine) as session:
        yield session
        session.rollback()


# --- runtime ---


@pytest.fixture(scope="session")
def redis_url() -> str:
    url = os.environ.get("TEST_REDIS_URL")
    if not url:
        pytest.skip("TEST_REDIS_URL is not set (try: make test-pg)")
    return url


@pytest.fixture(scope="session")
def chroma_url() -> str:
    url = os.environ.get("TEST_CHROMA_URL")
    if not url:
        pytest.skip("TEST_CHROMA_URL is not set (try: make test-pg)")
    deadline = time.monotonic() + 20
    while True:
        try:
            httpx.get(f"{url}/api/v2/heartbeat", timeout=1).raise_for_status()
            return url
        except httpx.HTTPError:
            assert time.monotonic() < deadline, "Chroma did not start"
            time.sleep(0.05)


@pytest.fixture(scope="session")
def settings(engine: Engine, redis_url: str) -> Settings:
    url = engine.url.render_as_string(hide_password=False)
    settings = Settings(
        _env_file=None, database_url=url, redis_url=redis_url, lease_ttl_s=5, lease_heartbeat_s=1
    )
    checkpointer.setup(settings)
    checkpointer.setup(settings)  # running it again must be harmless
    return settings


@pytest.fixture
def child_env(settings: Settings) -> dict[str, str]:
    """Environment for a process that should use the same servers."""
    return os.environ | {
        "MAW_DATABASE_URL": settings.database_url,
        "MAW_REDIS_URL": settings.redis_url,
        "MAW_CHROMA_URL": os.environ.get("TEST_CHROMA_URL", "http://127.0.0.1:1"),  # never a real one
        "MAW_LEASE_TTL_S": str(settings.lease_ttl_s),
        "MAW_LEASE_HEARTBEAT_S": str(settings.lease_heartbeat_s),
    }


class World:
    """Shortcuts for one test: create runs, build runtimes, and read what was stored."""

    def __init__(self, engine: Engine, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings
        self._runtimes: list[Runtime] = []

    def runtime(self, agents: Agents, *, memory: SharedMemory | None = None, **settings: Any) -> Runtime:
        settings_ = self.settings.model_copy(update=settings)
        runtime = create_runtime(settings_, agents, memory=memory or NullMemory())
        self._runtimes.append(runtime)
        return runtime

    def close(self) -> None:
        for runtime in self._runtimes:
            runtime.close()

    def create_run(self, goal: str = "The goal", **fields: Any) -> UUID:
        with Session(self.engine) as session:
            workspace = Workspace(name=str(uuid4()))
            session.add(workspace)
            session.flush()
            values = {"limits": RunLimits().model_dump(), "graph_version": GRAPH_VERSION} | fields
            run = WorkflowRun(workspace_id=workspace.id, goal=goal, **values)
            session.add(run)
            session.commit()
            return run.id

    def run(self, run_id: UUID) -> WorkflowRun:
        with Session(self.engine) as session:
            return session.get_one(WorkflowRun, run_id)

    def rows[T: Base](self, model: type[T], run_id: UUID) -> list[T]:
        with Session(self.engine) as session:
            return list(session.scalars(select(model).where(model.run_id == run_id)))  # type: ignore[attr-defined]

    def pending(self, run_id: UUID) -> Approval:
        (approval,) = [a for a in self.rows(Approval, run_id) if a.status == "pending"]
        return approval

    def set(self, model: type[Base], id_: UUID, **values: Any) -> None:
        """Change a row directly, for example to let time pass."""
        with self.engine.begin() as conn:
            conn.execute(update(model).where(model.id == id_).values(**values))  # type: ignore[attr-defined]

    def let_lease_expire(self, run_id: UUID) -> None:
        self.set(WorkflowRun, run_id, lease_expires_at=func.now() - timedelta(seconds=1))


def decide(events: EventLog, approval_id: UUID, *, approved: bool, feedback: str | None = None) -> UUID:
    with events.transaction() as tx:
        return approvals.decide(tx, approval_id, approved=approved, feedback=feedback)


@pytest.fixture
def world(engine: Engine, settings: Settings) -> Iterator[World]:
    world = World(engine, settings)
    yield world
    world.close()
    with engine.begin() as conn:
        conn.execute(delete(Workspace))
