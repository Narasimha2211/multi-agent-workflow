"""Live run events as Server-Sent Events.

Postgres is the source of truth, and Redis only makes it fast. The stream subscribes first, then replays what
is stored, so nothing falls in between. Overlap is removed by ``seq``. Publishing is best effort, so a gap in
``seq``, or a quiet period, sends the stream back to Postgres.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Protocol
from uuid import UUID

import redis
import redis.asyncio
from fastapi.sse import format_sse_event
from redis.asyncio.client import PubSub

from maw.runtime.events import channel
from maw.schemas.events import RunEvent, RunStatusChanged

log = logging.getLogger(__name__)

IDLE_S = 15.0  # also how often a proxy sees traffic
POLL_S = 2.0  # used while Redis is down
SUBSCRIBE_TIMEOUT_S = 2.0

KEEPALIVE = b": keepalive\n\n"


class Source(Protocol):
    async def wait(self) -> RunEvent | None:
        """The next published event, or None when it is time to check Postgres."""
        ...


@asynccontextmanager
async def listen(client: redis.asyncio.Redis, run_id: UUID) -> AsyncIterator[Listener]:
    """Subscribe to one run."""
    # Entered before subscribing, so a client that disconnects during the subscription leaves nothing behind.
    async with client.pubsub() as pubsub:
        live = False
        try:
            await pubsub.subscribe(channel(run_id))
            # ``subscribe`` only sends the command. Events may be missed until Redis confirms it.
            live = await pubsub.get_message(timeout=SUBSCRIBE_TIMEOUT_S) is not None
        except redis.RedisError:
            log.warning("cannot subscribe to run %s; polling instead", run_id, exc_info=True)
        yield Listener(pubsub, run_id, live=live)


class Listener:
    """A subscription to one run. Falls back to a timer if Redis fails."""

    def __init__(self, pubsub: PubSub, run_id: UUID, *, live: bool) -> None:
        self._pubsub = pubsub
        self._run_id = run_id
        self._live = live

    async def wait(self) -> RunEvent | None:
        if not self._live:
            await asyncio.sleep(POLL_S)
            return None
        try:
            message = await self._pubsub.get_message(ignore_subscribe_messages=True, timeout=IDLE_S)
        except redis.RedisError:
            log.warning("lost the subscription to run %s; polling instead", self._run_id, exc_info=True)
            self._live = False
            return None
        return None if message is None else RunEvent.model_validate_json(message["data"])


async def stream(
    source: Source,
    *,
    after: int,
    fetch: Callable[[int], Awaitable[Sequence[RunEvent]]],
    allowed: Callable[[], Awaitable[bool]],
) -> AsyncIterator[bytes]:
    """Every event after ``after``, in order and once each, until the run ends. ``source`` is already open.

    ``fetch`` reads the next batch after a ``seq``. ``allowed`` is asked now and then whether to go on.
    """
    last = after
    while True:
        while batch := await fetch(last):
            for event in batch:
                yield _encode(event)
                last = event.seq
                if _is_final(event):
                    return
        while (published := await source.wait()) is not None:
            if published.seq <= last:
                continue  # already replayed
            if published.seq > last + 1:
                break  # missed one: read it from Postgres
            yield _encode(published)
            last = published.seq
            if _is_final(published):
                return
        else:
            if not await allowed():
                return
            yield KEEPALIVE


def _is_final(event: RunEvent) -> bool:
    return isinstance(event.data, RunStatusChanged) and event.data.status.is_terminal


def _encode(event: RunEvent) -> bytes:
    return format_sse_event(data_str=event.model_dump_json(), event=event.data.type, id=str(event.seq))
