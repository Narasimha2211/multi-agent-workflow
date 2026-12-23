"""Deterministic stand-ins for models, tools, and embeddings."""

from tests.fakes.embeddings import FakeEmbeddings
from tests.fakes.llm import ScriptedLLM, ScriptError, calls_tool, says
from tests.fakes.tools import FakeInput, FakeOutput, FakeTool

__all__ = [
    "FakeEmbeddings",
    "FakeInput",
    "FakeOutput",
    "FakeTool",
    "ScriptError",
    "ScriptedLLM",
    "calls_tool",
    "says",
]
