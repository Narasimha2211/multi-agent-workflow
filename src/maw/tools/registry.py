"""The set of tools a graph may use."""

from __future__ import annotations

from collections.abc import Iterable

from maw.llm.base import ToolDefinition
from maw.tools.base import Tool


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.spec.name in self._tools:
                raise ValueError(f"duplicate tool name: {tool.spec.name}")
            self._tools[tool.spec.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """In a fixed order, so every request in a conversation has the same prefix."""
        return tuple(self._tools[name].spec.definition() for name in self.names)
