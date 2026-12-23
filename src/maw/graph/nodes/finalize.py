from __future__ import annotations

from maw.graph.deps import NodeContext
from maw.graph.state import State, Update, plan_of
from maw.schemas.enums import RunStatus


def finalize(state: State, ctx: NodeContext) -> Update:
    """Assemble the answer. A run that stopped early keeps every approved result."""
    results = state["results"]
    if state["outcome"]:
        parts = {task_id: result["output"] for task_id, result in results.items()}
        return {"final_output": _join(parts)}
    tasks = plan_of(state).tasks
    needed = {dependency for task in tasks for dependency in task.depends_on}
    parts = {task.id: results[task.id]["output"] for task in tasks if task.id not in needed}
    return {"final_output": _join(parts), "outcome": RunStatus.SUCCEEDED}


def _join(parts: dict[str, str]) -> str | None:
    if len(parts) <= 1:
        return next(iter(parts.values()), None)
    return "\n\n".join(f"## {task_id}\n\n{output}" for task_id, output in parts.items())
