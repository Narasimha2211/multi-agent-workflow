"""Checks the migration against the models without a database."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import CheckConstraint

from maw.db.models import Base

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def migration_sql() -> str:
    buffer = io.StringIO()
    config = Config(ROOT / "alembic.ini", output_buffer=buffer)
    config.set_main_option("sqlalchemy.url", "postgresql+psycopg://")
    command.upgrade(config, "head", sql=True)
    return buffer.getvalue()


def test_migration_creates_every_table_and_index(migration_sql: str) -> None:
    for table in Base.metadata.sorted_tables:
        assert f"CREATE TABLE {table.name} (" in migration_sql
        for index in table.indexes:
            assert f"INDEX {index.name} ON {table.name} " in migration_sql


def test_migration_check_constraints_match_the_models(migration_sql: str) -> None:
    """Alembic does not compare CHECK constraints, so a new enum value could silently miss its migration."""
    expected = [
        f"CONSTRAINT {check.name} CHECK ({check.sqltext})"
        for table in Base.metadata.sorted_tables
        for check in table.constraints
        if isinstance(check, CheckConstraint)
    ]
    assert expected
    assert [check for check in expected if check not in migration_sql] == []
    assert migration_sql.count(" CHECK (") == len(expected)
