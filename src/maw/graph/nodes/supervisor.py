from __future__ import annotations

from langgraph.types import Overwrite

from maw.graph.deps import NodeContext
from maw.graph.state import State, TaskResult, Update, dump, plan_of
from maw.llm.base import Message
from maw.llm.prompts import RESEARCH_SYSTEM, WRITER_SYSTEM, task_prompt
from maw.schemas.enums import WorkerKind


def supervisor(state: State, ctx: NodeContext) -> Update:
    """Store the task that was just approved and start the next one. Deterministic: no model call."""
    results = dict(state["results"])
    finished: dict[str, TaskResult] = {}
    if state["task_id"] is not None:  # the only way back here is an approval
        finished[state["task_id"]] = TaskResult(
            output=state["draft"],
            revisions=state["revisions"],
            approved_by=state["approved_by"],
        )
        results |= finished

    plan = plan_of(state)
    tasks = {task.id: task for task in plan.tasks}
    task = next((tasks[task_id] for task_id in plan.execution_order() if task_id not in results), None)
    messages: list[Message] = []
    if task is not None:
        dependencies = {task_id: results[task_id]["output"] for task_id in task.depends_on}
        system = RESEARCH_SYSTEM if task.worker is WorkerKind.RESEARCH else WRITER_SYSTEM
        messages = [
            Message(role="system", content=system),
            Message(role="user", content=task_prompt(state["goal"], task, dependencies)),
        ]
    return {
        "results": finished,
        "task_id": task.id if task else None,
        "messages": Overwrite([dump(message) for message in messages]),
        "draft": "",
        "review": None,
        "revisions": 0,
        "tool_calls": 0,
        "pending_tool": None,
        "grant": None,
        "decision": None,
    }
