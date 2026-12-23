"""Mistakes in the Docker and CI files that no linter finds."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
COMPOSE = (ROOT / "docker-compose.yml").read_text()
CI = (ROOT / ".github/workflows/ci.yml").read_text()


@pytest.mark.parametrize("image", ["postgres", "redis", "chromadb/chroma"])
def test_ci_tests_the_versions_that_compose_runs(image: str) -> None:
    pattern = rf"image: {image}:(\S+)"
    (version,) = re.findall(pattern, COMPOSE)
    assert re.findall(pattern, CI) == [version]


def test_the_chroma_server_matches_the_client() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (client,) = [package["version"] for package in lock["package"] if package["name"] == "chromadb"]
    assert f"chromadb/chroma:{client}" in COMPOSE


def test_ports_are_published_on_localhost_only() -> None:
    ports = re.findall(r"ports: \[(.+)\]", COMPOSE)
    assert sorted(ports) == [
        f'"127.0.0.1:{port}"' for port in ("5433:5432", "6380:6379", "8100:8100", "8601:8601")
    ]


def test_only_the_worker_gets_provider_keys() -> None:
    services = dict(re.findall(r"^  (\w+):\n((?:    .*\n|\n|  #.*\n)+)", COMPOSE, re.MULTILINE))
    assert {"api", "beat", "migrate", "ui", "worker"} <= services.keys()
    assert [name for name, body in services.items() if "API_KEY:" in body] == ["worker"]
    assert "API_KEY" not in COMPOSE.partition("\nservices:")[0]


def test_compose_passes_on_every_documented_setting() -> None:
    lines = [line.removeprefix("# ") for line in (ROOT / ".env.example").read_text().splitlines()]
    documented = {line.split("=")[0] for line in lines if re.match(r"[A-Z_]+=", line)}
    inside_the_image = {"MAW_API_HOST", "MAW_API_PORT", "MAW_WORKSPACE_FILES_DIR"}
    passed_on = set(re.findall(r"^ +([A-Z_]+):", COMPOSE, re.MULTILINE))
    assert documented - passed_on == inside_the_image
