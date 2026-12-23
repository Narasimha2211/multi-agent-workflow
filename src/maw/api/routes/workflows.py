from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, Response
from fastapi.responses import StreamingResponse

from maw.api import sse
from maw.api.auth import Principal, Reader, Submitter, is_active
from maw.api.errors import ApiError, not_found
from maw.api.services import Services, ServicesDep
from maw.db.repositories import runs as queries
from maw.hashing import json_sha256
from maw.runtime import runs
from maw.schemas.api import Page, WorkflowCreate, WorkflowDetail, WorkflowSummary
from maw.schemas.enums import RunStatus
from maw.schemas.events import RunEvent

router = APIRouter(prefix="/v1/workflows", tags=["workflows"])

IdempotencyKey = Annotated[str | None, Header(max_length=255, pattern=r"^[\x21-\x7e]+$")]
LastEventId = Annotated[int, Header(ge=0, le=2**63 - 1)]


@router.post("", status_code=202, responses={200: {"description": "Already submitted with this key"}})
async def submit_workflow(
    body: WorkflowCreate,
    caller: Submitter,
    services: ServicesDep,
    response: Response,
    idempotency_key: IdempotencyKey = None,
) -> WorkflowDetail:
    """Queue a run. Sending the same ``Idempotency-Key`` and body again returns the first run."""
    submission = await services.events.transact(
        lambda tx: runs.submit(
            tx,
            workspace_id=caller.workspace_id,
            goal=body.goal,
            limits=services.settings.limits.tightened_by(body.limits),
            idempotency_key=idempotency_key,
            request_hash=json_sha256(body.model_dump(mode="json", exclude_none=True)),
        )
    )
    if submission.created:
        await services.enqueue(lambda: services.queue.start(submission.run_id))
    else:
        response.status_code = 200
    response.headers["Location"] = f"{router.prefix}/{submission.run_id}"
    return await _load(services, caller, submission.run_id)


@router.get("")
async def list_workflows(
    caller: Reader,
    services: ServicesDep,
    status: RunStatus | None = None,
    before: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> Page[WorkflowSummary]:
    async with services.engine.connect() as conn:
        return await queries.list_runs(conn, caller.workspace_id, status=status, before=before, limit=limit)


@router.get("/{run_id}")
async def get_workflow(run_id: UUID, caller: Reader, services: ServicesDep) -> WorkflowDetail:
    return await _load(services, caller, run_id)


@router.post("/{run_id}/cancel", status_code=202)
async def cancel_workflow(run_id: UUID, caller: Submitter, services: ServicesDep) -> WorkflowDetail:
    """Stop a run. One that is running stops before its next step. Cancelling twice is fine."""
    await _load(services, caller, run_id)  # 404 unless it is in the caller's workspace
    accepted = await services.events.transact(lambda tx: runs.cancel(tx, run_id))
    run = await _load(services, caller, run_id)
    if not accepted and run.status is not RunStatus.CANCELLED:
        raise ApiError(409, "already_finished", f"the run already ended as {run.status.value}")
    return run


@router.get(
    "/{run_id}/events",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "Events until the run ends"},
        204: {"description": "The run has ended and there is nothing after Last-Event-ID"},
    },
)
async def stream_events(
    run_id: UUID, caller: Reader, services: ServicesDep, last_event_id: LastEventId = 0
) -> Response:
    """Replay the events after ``Last-Event-ID``, then follow the run live."""
    async with services.engine.connect() as conn:
        found = await queries.last_event(conn, caller.workspace_id, run_id)
    if found is None:
        raise not_found("workflow")
    status, newest = found
    if status.is_terminal and last_event_id >= newest:
        return Response(status_code=204)  # tells a browser's EventSource to stop reconnecting

    async def fetch(seq: int) -> Sequence[RunEvent]:
        # A connection per batch: a stream can stay open for days and must not hold one.
        async with services.engine.connect() as conn:
            return await queries.events_after(conn, run_id, seq)

    async def body() -> AsyncIterator[bytes]:
        async with sse.listen(services.redis, run_id) as listener:
            async for chunk in sse.stream(
                listener,
                after=min(last_event_id, newest),
                fetch=fetch,
                allowed=lambda: is_active(services.engine, caller.key_id),
            ):
                yield chunk

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(body(), media_type="text/event-stream", headers=headers)


async def _load(services: Services, caller: Principal, run_id: UUID) -> WorkflowDetail:
    async with services.engine.connect() as conn:
        run = await queries.get_run(conn, caller.workspace_id, run_id)
    if run is None:
        raise not_found("workflow")
    return run
