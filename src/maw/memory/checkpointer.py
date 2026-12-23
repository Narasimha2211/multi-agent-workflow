"""Durable LangGraph checkpoints in Postgres, in their own ``langgraph`` schema."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import make_url

from maw.settings import Settings, get_settings

SCHEMA = "langgraph"
_SETUP_LOCK = 7_301_944_021  # arbitrary advisory lock ID

type CheckpointPool = ConnectionPool[Connection[DictRow]]


def create_serializer() -> JsonPlusSerializer:
    """Refuses to load application types. Graph state is plain JSON, so none should ever be stored."""
    return JsonPlusSerializer(allowed_msgpack_modules=None)


def create_pool(settings: Settings) -> CheckpointPool:
    """Call this after a Celery worker forks: connections must not be shared between processes."""
    url = make_url(settings.database_url).set(drivername="postgresql")
    return ConnectionPool(
        url.render_as_string(hide_password=False),
        min_size=1,
        max_size=settings.db_pool_size,
        # The saver needs autocommit and dict rows. The search path keeps its tables out of ``public``.
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-c search_path={SCHEMA}",
        },
        open=True,
    )


class FencedPostgresSaver(PostgresSaver):
    """Calls ``before_write`` ahead of every write, so a worker that lost its lease cannot save progress."""

    def __init__(self, pool: CheckpointPool, before_write: Callable[[], object]) -> None:
        super().__init__(pool, serde=create_serializer())
        self._before_write = before_write

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._before_write()
        return super().put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._before_write()
        super().put_writes(config, writes, task_id, task_path)


def setup(settings: Settings) -> None:
    """Create or upgrade the checkpoint tables. Safe to run more than once and from several machines."""
    with create_pool(settings) as pool, pool.connection() as connection:
        connection.execute("SELECT pg_advisory_lock(%s)", (_SETUP_LOCK,))
        try:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
            PostgresSaver(connection).setup()
        finally:
            connection.execute("SELECT pg_advisory_unlock(%s)", (_SETUP_LOCK,))


if __name__ == "__main__":
    setup(get_settings())
