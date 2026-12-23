"""One JSON shape for every error: ``{"error": {"code", "message", "request_id"}}``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from maw.jsontext import clean_json
from maw.logs import request_id
from maw.runtime.approvals import ApprovalClosedError, ApprovalNotFoundError
from maw.runtime.runs import IdempotencyConflictError


class ApiError(Exception):
    def __init__(
        self, status: int, code: str, message: str, *, headers: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers


def not_found(what: str) -> ApiError:
    """Also used for things in another workspace, so nobody learns that they exist."""
    return ApiError(404, "not_found", f"{what} not found")


def error_response(
    status: int,
    code: str,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
    details: Sequence[object] | None = None,
) -> JSONResponse:
    error: dict[str, object] = {"code": code, "message": message, "request_id": request_id.get()}
    if details is not None:
        error["details"] = details
    return JSONResponse({"error": error}, status_code=status, headers=headers)


async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status, exc.code, exc.message, headers=exc.headers)


async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    code = HTTPStatus(exc.status_code).name.lower()
    return error_response(exc.status_code, code, exc.detail, headers=exc.headers)


async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Leaves out the rejected input: it may be large or private.
    details = [{"loc": clean_json(list(e["loc"])), "message": e["msg"]} for e in exc.errors()]
    return error_response(422, "validation_error", "the request is not valid", details=details)


async def _approval_missing(_: Request, __: ApprovalNotFoundError) -> JSONResponse:
    return error_response(404, "not_found", "approval not found")


async def _approval_closed(_: Request, __: ApprovalClosedError) -> JSONResponse:
    message = "this approval was already decided, expired, or superseded"
    return error_response(409, "approval_closed", message)


async def _idempotency_conflict(_: Request, __: IdempotencyConflictError) -> JSONResponse:
    message = "this Idempotency-Key was already used with a different request body"
    return error_response(409, "idempotency_conflict", message)


def install(app: FastAPI) -> None:
    app.exception_handler(ApiError)(_api_error)
    app.exception_handler(HTTPException)(_http_error)
    app.exception_handler(RequestValidationError)(_validation_error)
    app.exception_handler(ApprovalNotFoundError)(_approval_missing)
    app.exception_handler(ApprovalClosedError)(_approval_closed)
    app.exception_handler(IdempotencyConflictError)(_idempotency_conflict)
