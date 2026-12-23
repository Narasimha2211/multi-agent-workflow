"""The planner's output."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Self

from pydantic import Field, StringConstraints, model_validator

from maw.schemas.base import LLMModel, MediumText, ShortText
from maw.schemas.enums import WorkerKind

MAX_TASKS = 6

TaskId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]


class Task(LLMModel):
    id: TaskId = Field(description="Unique snake_case ID, e.g. 'find_sources'.")
    objective: MediumText = Field(description="What this task must produce.")
    worker: WorkerKind = Field(
        description="'research' can use tools; 'writer' only writes from earlier results."
    )
    depends_on: tuple[TaskId, ...] = Field(
        default=(), description="IDs of tasks whose results this task needs."
    )
    acceptance_criteria: tuple[ShortText, ...] = Field(
        min_length=1, max_length=6, description="Checkable statements that must hold for the result."
    )


class Plan(LLMModel):
    summary: ShortText = Field(description="One-sentence approach.")
    tasks: tuple[Task, ...] = Field(min_length=1, max_length=MAX_TASKS)

    @model_validator(mode="after")
    def _check_dependencies(self) -> Self:
        ids = [task.id for task in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task IDs must be unique")
        for task in self.tasks:
            if missing := set(task.depends_on) - set(ids):
                raise ValueError(f"task '{task.id}' depends on unknown tasks: {sorted(missing)}")
        self.execution_order()
        return self

    def execution_order(self) -> tuple[str, ...]:
        """Task IDs with dependencies first."""
        try:
            return tuple(TopologicalSorter({t.id: t.depends_on for t in self.tasks}).static_order())
        except CycleError as exc:
            raise ValueError(f"task dependencies form a cycle: {' -> '.join(exc.args[1])}") from exc
