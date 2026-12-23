"""What nodes may use. The runtime supplies durable implementations; tests supply fakes."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from langgraph.config import get_stream_writer

from maw.llm.metering import ModelHandle, TokenMeter, UsageSink
from maw.memory.base import MemoryStore
from maw.schemas.events import EventData
from maw.tools.executor import ToolExecutor
from maw.tools.ledger import ToolLedger
from maw.tools.registry import ToolRegistry


@dataclass(frozen=True, kw_only=True)
class GraphDeps:
    planner: ModelHandle
    worker: ModelHandle
    reviewer: ModelHandle
    tools: ToolRegistry
    memory: MemoryStore
    ledger: ToolLedger
    usage: UsageSink
    executor: ToolExecutor = field(default_factory=ToolExecutor)
    clock: Callable[[], float] = time.monotonic
    # Runs before every work node. The runtime raises here to stop a run that was cancelled or taken over.
    before_node: Callable[[], None] = lambda: None
    # Spent by attempts that crashed before their checkpoint, so the state does not know about it.
    lost_tokens: int = 0
    lost_seconds: float = 0.0


@dataclass(frozen=True)
class NodeContext:
    """Passed to nodes that do work. Interrupt nodes do not get one: they only see the state."""

    deps: GraphDeps
    meter: TokenMeter


def emit(event: EventData) -> None:
    """Send an event to whoever streams the graph with ``stream_mode="custom"``."""
    get_stream_writer()(event.model_dump(mode="json"))
