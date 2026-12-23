"""The HTTP API. Run with ``python -m maw.api.main``."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from maw.api import errors
from maw.api.middleware import RequestMiddleware
from maw.api.routes import approvals, health, workflows
from maw.api.services import Services, create_services
from maw.logs import configure_logging
from maw.settings import Settings, get_settings


def create_app(settings: Settings, *, services: Callable[[Settings], Services] = create_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services(settings)
        yield
        await app.state.services.close()

    app = FastAPI(title="Multi-Agent Workflow System", version="1", lifespan=lifespan)
    app.add_middleware(RequestMiddleware)
    errors.install(app)
    app.include_router(health.router)
    app.include_router(workflows.router)
    app.include_router(approvals.router)
    return app


def production_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    return create_app(settings)


if __name__ == "__main__":
    uvicorn.run(
        "maw.api.main:production_app",
        factory=True,
        host=get_settings().api_host,
        port=get_settings().api_port,
        log_config=None,  # keep our JSON logs
        access_log=False,  # the middleware writes them
        timeout_graceful_shutdown=5,  # event streams would otherwise keep the server alive
    )
