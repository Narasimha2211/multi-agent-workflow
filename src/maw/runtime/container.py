"""Builds the runtime of one process from settings."""

from __future__ import annotations

from dataclasses import dataclass

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from sqlalchemy import Engine

from maw.db.session import create_sync_engine
from maw.llm.factory import create_model
from maw.memory.checkpointer import CheckpointPool, create_pool
from maw.memory.null import NullMemory
from maw.runtime.events import EventLog, RedisPublisher
from maw.runtime.runner import Agents, Runner
from maw.settings import Settings
from maw.tools.builtin import create_registry


@dataclass(frozen=True)
class Runtime:
    engine: Engine
    checkpoints: CheckpointPool
    redis: redis.Redis
    events: EventLog
    runner: Runner

    def close(self) -> None:
        self.checkpoints.close()
        self.engine.dispose()
        self.redis.close()


def create_agents(settings: Settings) -> Agents:
    return Agents(
        planner=create_model(settings, "planner"),
        worker=create_model(settings, "worker"),
        reviewer=create_model(settings, "reviewer"),
        tools=create_registry(settings),
        memory=NullMemory(),
    )


def create_runtime(settings: Settings, agents: Agents) -> Runtime:
    engine = create_sync_engine(settings)
    checkpoints = create_pool(settings)
    # Short timeouts: publishing is best effort and must not hold up a run.
    client = redis.Redis.from_url(
        settings.redis_url, socket_timeout=2, socket_connect_timeout=2, retry=Retry(NoBackoff(), 1)
    )
    events = EventLog(engine, RedisPublisher(client))
    runner = Runner(engine=engine, checkpoints=checkpoints, events=events, agents=agents, settings=settings)
    return Runtime(engine=engine, checkpoints=checkpoints, redis=client, events=events, runner=runner)
