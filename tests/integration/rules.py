"""Stateless agents for tests that run workers in other processes. The goal's words choose the behaviour.

- "risky": the worker calls the risky ``send`` tool before answering
- "note-this": the worker saves ``NOTE`` as a memory at the end
- "crash-llm": the process kills itself during the worker's model call, the first time only
- "crash-tool": the process kills itself inside the ``send`` tool, after its side effect
"""

from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import NoReturn

from pydantic import BaseModel, JsonValue

from maw.llm.base import LLMRequest, LLMResponse
from maw.llm.metering import ModelHandle
from maw.runtime.runner import Agents
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext
from maw.tools.registry import ToolRegistry
from tests.fakes import FakeTool, calls_tool, says
from tests.unit.graph.harness import NO_MEMORIES, plans, reviews

NOTE: dict[str, JsonValue] = {"kind": "fact", "text": "The launch date is Friday", "confidence": 0.9}


def die() -> NoReturn:
    """No cleanup, no lease release: what a power cut or the OOM killer does."""
    os.kill(os.getpid(), signal.SIGKILL)
    raise AssertionError("unreachable")


class RuleLLM:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def complete(self, request: LLMRequest) -> LLMResponse:
        with (self._directory / "llm_calls").open("a") as file:
            file.write(f"{request.require_tool}\n")
        text = " ".join(message.content for message in request.messages)
        match request.require_tool:
            case "submit_plan":
                return plans()
            case "submit_review":
                return reviews()
            case "save_memories":
                return (
                    NO_MEMORIES
                    if "note-this" not in text
                    else calls_tool("save_memories", {"memories": [NOTE]})
                )
        if "crash-llm" in text and not (marker := self._directory / "crashed").exists():
            marker.touch()
            die()
        if "risky" in text and not any(message.role == "tool" for message in request.messages):
            return calls_tool("send", {"query": "hello"})
        return says("Done")


class SendTool(FakeTool):
    """Appends to a file, so side effects can be counted across processes."""

    def __init__(self, directory: Path, *, crash: bool) -> None:
        super().__init__("send", risk=RiskLevel.RISKY)
        self._directory = directory
        self._crash = crash

    def run(self, args: BaseModel, context: ToolContext) -> BaseModel:
        with (self._directory / "sent").open("a") as file:
            file.write(f"{context.execution_id}\n")
        if self._crash:
            die()
        return super().run(args, context)


def rule_agents(directory: Path, *, crash_tool: bool = False) -> Agents:
    model = ModelHandle(RuleLLM(directory), "rules")
    return Agents(
        planner=model,
        worker=model,
        reviewer=model,
        tools=ToolRegistry([SendTool(directory, crash=crash_tool)]),
    )


def lines(directory: Path, name: str) -> list[str]:
    path = directory / name
    return path.read_text().splitlines() if path.exists() else []
