"""Deterministic stand-ins for models, tools, and embeddings."""

from tests.fakes.embeddings import FakeEmbeddings
from tests.fakes.llm import ScriptedLLM, ScriptError, calls_tool, says
from tests.fakes.stores import FakeLedger, FakeMemory, FakeUsageSink, NullMemory
from tests.fakes.tools import FakeInput, FakeOutput, FakeTool

__all__ = [
    "FakeEmbeddings",
    "FakeInput",
    "FakeLedger",
    "FakeMemory",
    "FakeOutput",
    "FakeTool",
    "FakeUsageSink",
    "NullMemory",
    "ScriptError",
    "ScriptedLLM",
    "calls_tool",
    "says",
]
