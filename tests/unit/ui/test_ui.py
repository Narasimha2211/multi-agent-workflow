"""Text safety, and the app without an API."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from maw.schemas.enums import RunStatus
from maw.schemas.events import EventData, MemoryRetrieved, NodeFinished, RunEvent, RunStatusChanged
from maw.ui.client import ApiClient, ApiError
from maw.ui.text import STATUS_ICONS, describe, shorten, visible_json, without_images

APP = str(Path(__file__).parents[3] / "src/maw/ui/app.py")


def answer_with(monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], httpx.Response]) -> None:
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        ApiClient, "_http", lambda *_: httpx.Client(base_url="http://api", transport=transport)
    )


def test_images_in_model_output_are_not_loaded() -> None:
    assert (
        without_images("![x](https://evil.test/?d=1) ![y][ref]")
        == "!\\[x](https://evil.test/?d=1) !\\[y][ref]"
    )
    assert without_images("[a link](https://ok.test)!") == "[a link](https://ok.test)!"


def test_arguments_cannot_hide_characters() -> None:
    shown = visible_json({"to": "moc.live\u202e", "name": "Zoë 日本", "note": "a\u200bb"})
    assert "\\u202e" in shown
    assert "\\u200b" in shown
    assert "Zoë 日本" in shown
    assert "\u202e" not in shown


def test_every_status_has_an_icon() -> None:
    assert set(STATUS_ICONS) == set(RunStatus)


def test_describe() -> None:
    def line(data: EventData) -> str | None:
        return describe(RunEvent(run_id=uuid4(), seq=1, created_at=datetime.now(UTC), data=data))

    assert line(RunStatusChanged(status=RunStatus.FAILED, error="no key")) == "❌ failed: no key"
    assert line(MemoryRetrieved(memory_ids=(uuid4(),))) == "🧠 1 related memory found"
    assert line(MemoryRetrieved(memory_ids=())) is None
    assert line(NodeFinished(node="planner", step=1, tokens_used=1)) is None


def test_shorten() -> None:
    assert shorten("a\n b") == "a b"
    assert len(shorten("x" * 200)) == 90


@pytest.mark.parametrize(
    ("respond", "message"),
    [
        (lambda _: httpx.Response(409, json={"error": {"message": "already decided"}}), "already decided"),
        (lambda _: httpx.Response(502, text="<html>"), "status 502"),
        (lambda _: httpx.Response(302, headers={"Location": "https://evil.test"}), "status 302"),
    ],
)
def test_api_errors_become_readable(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], httpx.Response], message: str
) -> None:
    answer_with(monkeypatch, respond)
    with pytest.raises(ApiError, match=message):
        ApiClient("http://api", "maw_x").run(uuid4())


def test_the_app_asks_for_a_key_first() -> None:
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert "API key" in app.info[0].value
    assert not app.text_area


@pytest.mark.parametrize(("key", "error"), [("maw_x", "cannot reach the API"), ("clé", "not an API key")])
def test_the_app_explains_problems(monkeypatch: pytest.MonkeyPatch, key: str, error: str) -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    answer_with(monkeypatch, refuse)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.text_input(key="api_key").set_value(key).run()
    assert not app.exception
    assert error in app.error[0].value
