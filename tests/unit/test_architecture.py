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


@pytest.mark.parametrize(
    "source",
    ["import celery", "from fastapi import FastAPI", "from maw import worker", "import maw.api.main"],
)
def test_checker_catches_violations(source: str) -> None:
    assert forbidden_imports(source)


def test_checker_allows_similar_names() -> None:
    assert not forbidden_imports("import celery_stubs\nfrom maw.schemas import api")
