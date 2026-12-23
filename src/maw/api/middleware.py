"""Request IDs, access logs, a body size limit, and a clean 500. Plain ASGI, so streaming is not buffered."""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from maw.api.errors import error_response
from maw.logs import request_id

log = logging.getLogger("maw.access")

MAX_BODY_BYTES = 256 * 1024
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_QUIET = {"/healthz", "/readyz"}


class RequestMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        given = Headers(scope=scope).get("x-request-id", "")
        current = given if _SAFE_ID.fullmatch(given) else uuid.uuid4().hex
        token = request_id.set(current)
        started = time.monotonic()
        status: int | None = None
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, "the request body is too large")
            return message

        async def tagged_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = current
            await send(message)

        try:
            await self._app(scope, limited_receive, tagged_send)
        except Exception:
            if status is not None:
                raise  # too late for an error response: let the server drop the connection
            log.exception("unhandled error")
            await error_response(500, "internal_error", "something went wrong")(scope, receive, tagged_send)
        finally:
            if scope["path"] not in _QUIET:
                fields = {
                    "method": scope["method"],
                    "path": scope["path"],  # not the query string or headers, which may hold secrets
                    "status": status,
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }
                log.info("request", extra=fields)
            request_id.reset(token)
