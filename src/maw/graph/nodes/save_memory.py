from __future__ import annotations

import logging

from maw.graph.deps import NodeContext
from maw.graph.state import State, Update
from maw.llm.base import Message
from maw.llm.prompts import MEMORY_SYSTEM, memory_prompt
from maw.llm.structured import request_structured
from maw.schemas.memory import MemoryExtraction

log = logging.getLogger(__name__)


def save_memory(state: State, ctx: NodeContext) -> Update:
    """Runs only after success. The answer already exists, so nothing here may fail the run."""
    try:
        extraction = request_structured(
            ctx.meter,
            ctx.deps.worker,
            [
                Message(role="system", content=MEMORY_SYSTEM),
                Message(role="user", content=memory_prompt(state["goal"], state["final_output"] or "")),
            ],
            schema=MemoryExtraction,
            tool_name="save_memories",
            description="Save what is worth remembering for future workflows.",
        )
        if extraction.memories:
            ctx.deps.memory.save(state["workspace_id"], state["run_id"], extraction.memories)
    except Exception:
        log.warning("saving memories failed", exc_info=True)
    return {}
