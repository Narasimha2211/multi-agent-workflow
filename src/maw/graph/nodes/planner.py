from __future__ import annotations

from maw.graph.deps import NodeContext, emit
from maw.graph.state import State, Update, dump, load
from maw.llm.base import Message
from maw.llm.prompts import PLANNER_SYSTEM, planner_prompt
from maw.llm.structured import request_structured
from maw.schemas.events import PlanCreated
from maw.schemas.memory import MemoryHit
from maw.schemas.plan import Plan


def planner(state: State, ctx: NodeContext) -> Update:
    memories = [load(MemoryHit, memory) for memory in state["memories"]]
    plan = request_structured(
        ctx.meter,
        ctx.deps.planner,
        [
            Message(role="system", content=PLANNER_SYSTEM),
            Message(role="user", content=planner_prompt(state["goal"], memories)),
        ],
        schema=Plan,
        tool_name="submit_plan",
        description="Submit the plan: the tasks, who does each, what each depends on, and how to check it.",
    )
    emit(PlanCreated(plan=plan))
    return {"plan": dump(plan)}
