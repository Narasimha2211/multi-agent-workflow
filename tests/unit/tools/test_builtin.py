from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from maw.schemas.enums import RiskLevel
from maw.settings import Settings
from maw.tools.base import ToolContext, ToolError
from maw.tools.builtin import create_registry
from maw.tools.builtin.calculator import Calculator, CalculatorInput
from maw.tools.builtin.files import MAX_READ_BYTES, ReadFile, ReadFileInput, WriteFile, WriteFileInput
from maw.tools.builtin.search import WebSearch, WebSearchInput

WORKSPACE = "00000000-0000-0000-0000-000000000001"
CONTEXT = ToolContext(run_id="r", workspace_id=WORKSPACE, execution_id="e")


def test_registry_marks_exactly_the_side_effecting_tools_as_risky() -> None:
    registry = create_registry(Settings(tavily_api_key=SecretStr("k")))
    risk = {name: tool.spec.risk for name in registry.names if (tool := registry.get(name))}
    assert {name for name, level in risk.items() if level is RiskLevel.RISKY} == {"write_file", "http_post"}
    assert {name for name, level in risk.items() if level is RiskLevel.SAFE} == {
        "web_search",
        "http_fetch",
        "calculator",
        "read_file",
    }


def test_web_search_is_offered_only_with_a_key() -> None:
    assert "web_search" not in create_registry(Settings()).names


# --- calculator ---


def calculate(expression: str) -> int | float:
    return Calculator().run(CalculatorInput(expression=expression), CONTEXT).result


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", 14), ("-(7 // 2) % 5", 2), ("2 ** 10", 1024), ("(1250 * 1.08) / 12", 112.5), ("+1", 1)],
)
def test_calculator(expression: str, expected: float) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "().__class__",
        "x + 1",
        "'a' * 9",
        "True + 1",
        "[1][0]",
        "1 if 1 else 2",
        "1 / 0",
        "9 ** 9 ** 9",
        "(-8) ** 0.5",
        "1e308 * 10",
        "1 +",
        "(" * 199,
        "2j * 2",
    ],
)
def test_calculator_rejects(expression: str) -> None:
    with pytest.raises(ToolError, match="cannot evaluate"):
        calculate(expression)


# --- files ---


def write(root: Path, path: str, content: str = "hello", overwrite: bool = False) -> None:
    WriteFile(root).run(WriteFileInput(path=path, content=content, overwrite=overwrite), CONTEXT)


def read(root: Path, path: str) -> str:
    return ReadFile(root).run(ReadFileInput(path=path), CONTEXT).content


def test_write_then_read(tmp_path: Path) -> None:
    write(tmp_path, "reports/q3.md", "héllo")
    assert read(tmp_path, "reports/q3.md") == "héllo"
    folder = tmp_path / WORKSPACE / "reports"
    assert os.listdir(folder) == ["q3.md"]  # no temporary files left behind


def test_write_replaces_a_file_only_when_told_to(tmp_path: Path) -> None:
    write(tmp_path, "a.txt", "one")
    with pytest.raises(ToolError, match="already exists"):
        write(tmp_path, "a.txt", "two")
    assert read(tmp_path, "a.txt") == "one"
    write(tmp_path, "a.txt", "two", overwrite=True)
    assert read(tmp_path, "a.txt") == "two"
    assert os.listdir(tmp_path / WORKSPACE) == ["a.txt"]


@pytest.mark.parametrize(
    "path", ["../other/secret.txt", "/etc/passwd", "a/../../x", ".", "a\0b", "link/x", "leak"]
)
def test_paths_cannot_leave_the_workspace(tmp_path: Path, path: str) -> None:
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    home = tmp_path / WORKSPACE
    home.mkdir()
    (home / "link").symlink_to(outside)
    (home / "leak").symlink_to(outside / "secret.txt")
    with pytest.raises(ToolError):
        read(tmp_path, path)
    with pytest.raises(ToolError):
        write(tmp_path, path, overwrite=True)
    assert (outside / "secret.txt").read_text() == "secret"
    assert os.listdir(outside) == ["secret.txt"]


def test_read_limits(tmp_path: Path) -> None:
    home = tmp_path / WORKSPACE
    home.mkdir()
    (home / "big.txt").write_text("x" * (MAX_READ_BYTES + 1))
    (home / "binary").write_bytes(b"\0\1")
    os.mkfifo(home / "pipe")
    result = ReadFile(tmp_path).run(ReadFileInput(path="big.txt"), CONTEXT)
    assert (len(result.content), result.truncated) == (MAX_READ_BYTES, True)
    for path in ("binary", "pipe", "missing.txt"):
        with pytest.raises(ToolError):
            read(tmp_path, path)


# --- web_search ---


def search(response: httpx.Response) -> tuple[WebSearch, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return WebSearch(SecretStr("tvly-key"), transport=httpx.MockTransport(handle)), seen


def test_web_search() -> None:
    item = {"title": "T", "url": "https://a.test", "content": "c" * 2_000, "score": 0.5}
    tool, seen = search(httpx.Response(200, json={"results": [item] * 7, "answer": None}))
    results = tool.run(WebSearchInput(query="q"), CONTEXT).results
    assert (len(results), len(results[0].snippet)) == (5, 1_000)
    assert json.loads(seen[0].content) == {"query": "q", "max_results": 5}
    assert seen[0].headers["authorization"] == "Bearer tvly-key"


@pytest.mark.parametrize(
    ("response", "retryable"),
    [
        (httpx.Response(401), False),
        (httpx.Response(429), True),
        (httpx.Response(500), True),
        (httpx.Response(200, json={"unexpected": 1}), False),
    ],
)
def test_web_search_errors(response: httpx.Response, retryable: bool) -> None:
    with pytest.raises(ToolError) as error:
        search(response)[0].run(WebSearchInput(query="q"), CONTEXT)
    assert error.value.retryable is retryable
    assert "tvly-key" not in str(error.value)
