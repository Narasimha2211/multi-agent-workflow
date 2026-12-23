"""Engines: async for the API, sync for Celery workers. Both use psycopg 3."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from maw.settings import Settings


def create_sync_engine(settings: Settings) -> Engine:
    """Call this after a Celery worker forks: connections must not be shared between processes."""
    return create_engine(settings.database_url, pool_size=settings.db_pool_size, pool_pre_ping=True)


def create_api_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        pool_pre_ping=True,
        hide_parameters=True,  # errors are logged, and parameters hold key hashes and user text
        connect_args={"connect_timeout": 5},
    )
