"""What the routes need, built once per process."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Protocol
from uuid import UUID

import redis.asyncio
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine

from maw.db.session import create_api_engine
from maw.runtime.events import AsyncEventLog
from maw.settings import Settings
from maw.worker.celery_app import create_app as create_celery
from maw.worker.queue import CeleryQueue

log = logging.getLogger(__name__)

ENQUEUE_TIMEOUT_S = 3


class Queue(Protocol):
    def start(self, run_id: UUID) -> None: ...

    def resume(self, run_id: UUID, approval_id: UUID) -> None: ...


@dataclass(frozen=True)
class Services:
    settings: Settings
    engine: AsyncEngine
    redis: redis.asyncio.Redis
    events: AsyncEventLog
    queue: Queue

    async def enqueue(self, send: Callable[[], None]) -> None:
        """Best effort. The work is already committed, so if this fails the sweeper enqueues it later."""
        try:
            async with asyncio.timeout(ENQUEUE_TIMEOUT_S):
                await asyncio.to_thread(send)
        except Exception:
            log.warning("could not enqueue; the sweeper will retry", exc_info=True)

    async def close(self) -> None:
        await self.redis.aclose()
        await self.engine.dispose()


def create_services(settings: Settings) -> Services:
    """Opens no connections yet."""
    engine = create_api_engine(settings)
    client = redis.asyncio.Redis.from_url(settings.redis_url, socket_timeout=2, socket_connect_timeout=2)
    return Services(
        settings=settings,
        engine=engine,
        redis=client,
        events=AsyncEventLog(engine, client),
        queue=CeleryQueue(create_celery(settings)),
    )


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
