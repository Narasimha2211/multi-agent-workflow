"""Deterministic stand-ins for models, tools, and embeddings."""

from tests.fakes.embeddings import FakeEmbeddings
from tests.fakes.llm import ScriptedLLM, ScriptError, calls_tool, says
from tests.fakes.stores import FakeLedger, FakeMemory, FakeUsageSink
from tests.fakes.tools import FakeInput, FakeOutput, FakeTool

__all__ = [
    "FakeEmbeddings",
    "FakeInput",
    "FakeLedger",
    "FakeMemory",
    "FakeOutput",
    "FakeTool",
    "FakeUsageSink",
    "ScriptError",
    "ScriptedLLM",
    "calls_tool",
    "says",
]
