from __future__ import annotations

import logging

from maw.graph.deps import NodeContext, emit
from maw.graph.state import State, Update, dump
from maw.schemas.events import MemoryRetrieved

log = logging.getLogger(__name__)


def load_memory(state: State, ctx: NodeContext) -> Update:
    try:
        hits = ctx.deps.memory.search(state["workspace_id"], state["goal"])
    except Exception:  # memory is optional: a run without it is better than no run
        log.warning("memory search failed; continuing without memories", exc_info=True)
        hits = []
    emit(MemoryRetrieved(memory_ids=tuple(hit.id for hit in hits)))
    return {"memories": [dump(hit) for hit in hits]}
