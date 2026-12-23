"""The HTTP layer without a database: auth, roles, validation, errors, and logs."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from maw.api import auth
from maw.api.auth import Principal, generate_key, hash_key
from maw.api.main import create_app
from maw.api.middleware import MAX_BODY_BYTES
from maw.logs import JsonFormatter, request_id
from maw.schemas.enums import ApiKeyRole
from maw.settings import Settings

ID = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def app() -> FastAPI:
    return create_app(Settings())


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def log_in(app: FastAPI, role: ApiKeyRole) -> None:
    principal = Principal(key_id=uuid4(), workspace_id=uuid4(), role=role)
    app.dependency_overrides[auth.get_principal] = lambda: principal


# --- auth ---


def api_routes(app: FastAPI) -> set[tuple[str, str]]:
    """From the OpenAPI document, so a new route cannot be forgotten here."""
    return {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if path.startswith("/v1/")
    }


def test_every_api_route_needs_a_key(app: FastAPI, client: TestClient) -> None:
    routes = api_routes(app)
    assert len(routes) == 8
    for method, path in routes:
        response = client.request(method, path.replace("{run_id}", ID).replace("{approval_id}", ID))
        assert response.status_code == 401, (method, path)
        assert response.headers["WWW-Authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize("header", ["Bearer nonsense", "Bearer ", "Basic bWF3Xzp4", "maw_abc"])
def test_malformed_credentials_are_rejected_without_a_query(client: TestClient, header: str) -> None:
    assert client.get("/v1/workflows", headers={"Authorization": header}).status_code == 401


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_a_submitter_cannot_decide(app: FastAPI, client: TestClient, action: str) -> None:
    log_in(app, ApiKeyRole.SUBMITTER)
    response = client.post(f"/v1/approvals/{ID}/{action}")
    assert response.status_code == 403
    assert "approver" in response.json()["error"]["message"]


def test_keys_are_random_and_hashed() -> None:
    assert generate_key() != generate_key()
    assert len(generate_key()) >= 47
    assert len(hash_key("maw_x")) == 32


# --- validation and errors ---


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({}, {}),
        ({"goal": " \0 "}, {}),
        ({"goal": "x", "surprise": 1}, {}),
        ({"goal": "x", "limits": {"max_steps": 0}}, {}),
        ({"goal": "x"}, {"Idempotency-Key": "k" * 256}),
        ({"goal": "x"}, {"Idempotency-Key": "has space"}),
    ],
)
def test_invalid_submissions(
    app: FastAPI, client: TestClient, body: dict[str, object], headers: dict[str, str]
) -> None:
    log_in(app, ApiKeyRole.SUBMITTER)
    response = client.post("/v1/workflows", json=body, headers=headers)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_validation_errors_do_not_repeat_the_input(app: FastAPI, client: TestClient) -> None:
    log_in(app, ApiKeyRole.SUBMITTER)
    raw = '{"goal": ["private"], "bad\\ud800": 1}'  # a lone surrogate cannot be encoded in a response
    response = client.post("/v1/workflows", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "private" not in response.text


@pytest.mark.parametrize("value", ["-1", "x", str(2**63)])
def test_invalid_last_event_id(app: FastAPI, client: TestClient, value: str) -> None:
    log_in(app, ApiKeyRole.SUBMITTER)
    response = client.get(f"/v1/workflows/{ID}/events", headers={"Last-Event-ID": value})
    assert response.status_code == 422


def test_large_bodies_are_refused_before_auth(client: TestClient) -> None:
    response = client.post("/v1/workflows", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"]


def test_unknown_routes_use_the_same_error_shape(client: TestClient) -> None:
    response = client.get("/nope")
    error = response.json()["error"]
    assert (response.status_code, error["code"]) == (404, "not_found")
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_unexpected_errors_are_logged_but_not_shown(
    app: FastAPI, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> None:
        raise RuntimeError("secret detail")

    app.router.routes.append(APIRoute("/broken", broken))
    response = client.get("/broken")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert response.headers["X-Request-ID"]
    assert "secret detail" not in response.text
    assert "secret detail" in caplog.text


# --- request IDs, logs, health ---


def test_request_id_is_kept_only_if_it_is_harmless(client: TestClient) -> None:
    assert client.get("/healthz", headers={"X-Request-ID": "abc-1"}).headers["X-Request-ID"] == "abc-1"
    assert client.get("/healthz", headers={"X-Request-ID": 'a" b'}).headers["X-Request-ID"] != 'a" b'


def test_access_log_has_no_secrets(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    headers = {"Authorization": "Bearer hunter2", "X-Request-ID": "req-1"}
    client.get("/v1/workflows?token=hunter2", headers=headers)
    (record,) = [r for r in caplog.records if r.name == "maw.access"]
    entry = json.loads(JsonFormatter().format(record))
    assert (entry["method"], entry["path"], entry["status"]) == ("GET", "/v1/workflows", 401)
    assert "hunter2" not in json.dumps(entry)


def test_log_lines_are_single_json_objects() -> None:
    token = request_id.set("req-1")
    try:
        raise ValueError("boom")
    except ValueError as exc:
        info = (type(exc), exc, exc.__traceback__)
        record = logging.LogRecord("x", logging.ERROR, "f", 1, "two\n%s", ("lines",), info)
    line = JsonFormatter().format(record)
    request_id.reset(token)
    assert "\n" not in line
    entry = json.loads(line)
    assert (entry["message"], entry["request_id"]) == ("two\nlines", "req-1")
    assert "boom" in entry["exception"]


def test_health_does_not_depend_on_other_services(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    response = client.get("/readyz")  # connections are blocked in unit tests
    assert response.status_code == 503
    assert response.json()["checks"] == {"postgres": "unavailable", "redis": "unavailable"}
