"""Typed client for the HTTP API."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID

import httpx
from pydantic import BaseModel, JsonValue

from maw.schemas.api import ApprovalView, Page, WorkflowDetail, WorkflowSummary
from maw.schemas.events import RunEvent

TIMEOUT_S = 15.0
QUIET_S = 1.0


class ApiError(Exception):
    """The message can be shown to the user."""


class ApiClient:
    def __init__(self, base_url: str, key: str) -> None:
        self._base_url = base_url
        self._key = key

    def submit(self, goal: str, idempotency_key: str) -> WorkflowDetail:
        headers = {"Idempotency-Key": idempotency_key}
        return self._send(WorkflowDetail, "POST", "/v1/workflows", json={"goal": goal}, headers=headers)

    def run(self, run_id: UUID) -> WorkflowDetail:
        return self._send(WorkflowDetail, "GET", f"/v1/workflows/{run_id}")

    def runs(self, before: UUID | None = None) -> Page[WorkflowSummary]:
        params = {"before": str(before)} if before else {}
        return self._send(Page[WorkflowSummary], "GET", "/v1/workflows", params=params)

    def cancel(self, run_id: UUID) -> WorkflowDetail:
        return self._send(WorkflowDetail, "POST", f"/v1/workflows/{run_id}/cancel")

    def approvals(self, run_id: UUID | None = None) -> Page[ApprovalView]:
        params = {"run_id": str(run_id)} if run_id else {}
        return self._send(Page[ApprovalView], "GET", "/v1/approvals", params=params)

    def decide(self, approval_id: UUID, *, approved: bool, feedback: str | None) -> ApprovalView:
        action = "approve" if approved else "reject"
        path = f"/v1/approvals/{approval_id}/{action}"
        return self._send(ApprovalView, "POST", path, json={"feedback": feedback})

    def events(self, run_id: UUID, after: int) -> Iterator[RunEvent]:
        """Events after ``after``, live, until the run ends or nothing arrives for a second.

        Returning when it is quiet lets Streamlit react to clicks. The caller continues with the last ``seq``.
        """
        headers = {"Last-Event-ID": str(after)}
        timeout = httpx.Timeout(TIMEOUT_S, read=QUIET_S)
        try:
            with (
                self._http(timeout) as http,
                http.stream("GET", f"/v1/workflows/{run_id}/events", headers=headers) as response,
            ):
                if response.is_error:
                    response.read()
                    raise ApiError(_message(response))
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        yield RunEvent.model_validate_json(line.removeprefix("data: "))
        except httpx.ReadTimeout:
            return
        except httpx.HTTPError as exc:
            raise ApiError(f"cannot reach the API at {self._base_url}") from exc

    def _http(self, timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url, headers={"Authorization": f"Bearer {self._key}"}, timeout=timeout
        )

    def _send[T: BaseModel](
        self,
        model: type[T],
        method: str,
        path: str,
        *,
        json: dict[str, JsonValue] | None = None,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> T:
        try:
            with self._http(httpx.Timeout(TIMEOUT_S)) as http:
                response = http.request(method, path, json=json, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise ApiError(f"cannot reach the API at {self._base_url}") from exc
        if not response.is_success:
            raise ApiError(_message(response))
        return model.model_validate_json(response.content)


def _message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):  # not from our API, for example a proxy
        return f"the API answered with status {response.status_code}"
