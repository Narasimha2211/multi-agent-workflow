from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from maw.api.services import ServicesDep

log = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

CHECK_TIMEOUT_S = 2


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """The process is up. Checks nothing else, so an outage elsewhere does not restart the API."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(services: ServicesDep) -> JSONResponse:
    """Postgres and Redis can be reached."""

    async def postgres() -> None:
        async with services.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def redis() -> None:
        await services.redis.ping()

    names = ("postgres", "redis")
    results = await asyncio.gather(_passes(postgres), _passes(redis))
    checks = {name: "ok" if ok else "unavailable" for name, ok in zip(names, results, strict=True)}
    ready = all(results)
    return JSONResponse(
        {"status": "ok" if ready else "unavailable", "checks": checks}, status_code=200 if ready else 503
    )


async def _passes(check: Callable[[], Awaitable[None]]) -> bool:
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            await check()
    except Exception:
        log.warning("a readiness check failed", exc_info=True)
        return False
    return True
