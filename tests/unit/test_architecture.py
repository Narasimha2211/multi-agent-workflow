"""Import rules from CLAUDE.md."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[2] / "src"
CORE_PACKAGES = ("graph", "schemas", "llm", "tools", "memory")
FORBIDDEN = ("celery", "fastapi", "starlette", "maw.api", "maw.worker", "maw.runtime")


def forbidden_imports(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "use absolute imports"
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        found |= {name for name in names if any(f"{name}.".startswith(f"{bad}.") for bad in FORBIDDEN)}
    return found


@pytest.mark.parametrize("package", CORE_PACKAGES)
def test_core_packages_do_not_import_the_outer_layers(package: str) -> None:
    files = list((SRC / "maw" / package).rglob("*.py"))
    assert files
    violations = {str(f.relative_to(SRC)): bad for f in files if (bad := forbidden_imports(f.read_text()))}
    assert violations == {}


def test_runtime_does_not_import_celery() -> None:
    files = (SRC / "maw/runtime").rglob("*.py")
    bad = {
        name for f in files for name in forbidden_imports(f.read_text()) if not name.startswith("maw.runtime")
    }
    assert bad == set()


def test_the_ui_only_uses_the_api() -> None:
    files = list((SRC / "maw/ui").glob("*.py"))
    assert files
    modules = {
        node.module or ""
        for file in files
        for node in ast.walk(ast.parse(file.read_text()))
        if isinstance(node, ast.ImportFrom)
    }
    allowed = ("maw.schemas", "maw.settings", "maw.ui")
    assert {m for m in modules if m.startswith("maw") and not m.startswith(allowed)} == set()


def test_nothing_uses_the_scripted_demo_agents() -> None:
    files = [f for f in (SRC / "maw").rglob("*.py") if f.parent.name != "demo"]
    assert [str(f.relative_to(SRC)) for f in files if "maw.demo" in f.read_text()] == []


@pytest.mark.parametrize(
    "source",
    ["import celery", "from fastapi import FastAPI", "from maw import worker", "import maw.api.main"],
)
def test_checker_catches_violations(source: str) -> None:
    assert forbidden_imports(source)


def test_checker_allows_similar_names() -> None:
    assert not forbidden_imports("import celery_stubs\nfrom maw.schemas import api")


INTERRUPT_NODES = ("tool_gate", "human_review")


@pytest.mark.parametrize("name", INTERRUPT_NODES)
def test_interrupt_nodes_cannot_have_side_effects(name: str) -> None:
    """They re-run from the top on resume. They get only the state, and import nothing that does I/O."""
    tree = ast.parse((SRC / "maw/graph/nodes" / f"{name}.py").read_text())
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    allowed = ("maw.schemas", "maw.graph.state", "maw.graph.guards", "maw.graph.routing", "maw.llm.prompts")
    assert {m for m in imports if m and m.startswith("maw.") and not m.startswith(allowed)} <= {
        "maw.llm.base"
    }
    assert not any(isinstance(node, ast.Import | ast.Try) for node in ast.walk(tree))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert [arg.arg for arg in function.args.args] == ["state"]


def test_only_the_known_nodes_interrupt() -> None:
    nodes = (SRC / "maw/graph/nodes").glob("*.py")
    assert {path.stem for path in nodes if "interrupt(" in path.read_text()} == set(INTERRUPT_NODES)
