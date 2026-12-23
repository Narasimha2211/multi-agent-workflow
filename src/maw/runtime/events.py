"""Run events: appended to Postgres, then published to Redis once the transaction commits."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol
from uuid import UUID

import redis
from sqlalchemy import Connection, Engine, insert, update

from maw.db.models import RunEventRow, WorkflowRun
from maw.jsontext import clean_json
from maw.schemas.events import EventData, RunEvent

log = logging.getLogger(__name__)


def channel(run_id: UUID) -> str:
    return f"maw:run:{run_id}"


class Publisher(Protocol):
    def publish(self, event: RunEvent) -> None:
        """Best effort. Must not raise: the event is already stored, and clients replay from Postgres."""
        ...


class RedisPublisher:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    def publish(self, event: RunEvent) -> None:
        try:
            self._client.publish(channel(event.run_id), event.model_dump_json())
        except redis.RedisError:
            log.warning("could not publish event %s of run %s", event.seq, event.run_id, exc_info=True)


class Transaction:
    """A database transaction that can also record events."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self.events: list[RunEvent] = []

    def emit(self, run_id: UUID, data: EventData, *, node: str | None = None) -> None:
        # Incrementing the counter locks the run row, so events of one run commit in ``seq`` order.
        seq = self.conn.execute(
            update(WorkflowRun)
            .where(WorkflowRun.id == run_id)
            .values(last_event_seq=WorkflowRun.last_event_seq + 1)
            .returning(WorkflowRun.last_event_seq)
        ).scalar_one()
        payload = clean_json(data.model_dump(mode="json"))
        created_at = self.conn.execute(
            insert(RunEventRow)
            .values(run_id=run_id, seq=seq, type=data.type, node=node, data=payload)
            .returning(RunEventRow.created_at)
        ).scalar_one()
        self.events.append(RunEvent(run_id=run_id, seq=seq, node=node, created_at=created_at, data=data))


class EventLog:
    def __init__(self, engine: Engine, publisher: Publisher) -> None:
        self._engine = engine
        self._publisher = publisher

    @contextmanager
    def transaction(self) -> Iterator[Transaction]:
        with self._engine.begin() as conn:
            transaction = Transaction(conn)
            yield transaction
        for event in transaction.events:  # only reached if the commit succeeded
            self._publisher.publish(event)
