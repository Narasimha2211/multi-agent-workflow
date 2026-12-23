"""The merge of stored and published events, with a scripted source."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from uuid import UUID, uuid4

from maw.api.sse import KEEPALIVE, stream
from maw.schemas.enums import RunStatus
from maw.schemas.events import NodeStarted, RunEvent, RunStatusChanged

RUN = uuid4()


def event(seq: int, *, final: bool = False) -> RunEvent:
    data = RunStatusChanged(status=RunStatus.SUCCEEDED) if final else NodeStarted(node="planner", step=seq)
    return RunEvent(run_id=RUN, seq=seq, created_at=datetime.now(UTC), data=data)


class Script:
    """``published`` arrives one by one. A function runs first, for example to store more events."""

    def __init__(
        self, stored: list[RunEvent], published: Sequence[RunEvent | Callable[[], RunEvent | None] | None]
    ) -> None:
        self.stored = stored
        self._published = iter(published)
        self.allowed = True

    async def wait(self) -> RunEvent | None:
        item = next(self._published)
        return item() if callable(item) else item

    async def fetch(self, after: int) -> list[RunEvent]:
        return [e for e in self.stored if e.seq > after][:2]  # small batches

    async def is_allowed(self) -> bool:
        return self.allowed

    async def run(self, after: int = 0) -> list[int | str]:
        """The IDs that were sent. A keepalive is "-"."""
        chunks = stream(self, after=after, fetch=self.fetch, allowed=self.is_allowed)
        return [
            "-" if chunk == KEEPALIVE else int(chunk.decode().split("id: ")[1].split("\n")[0])
            async for chunk in chunks
        ]


async def test_replay_pages_through_everything_and_stops_at_the_end() -> None:
    stored = [event(1), event(2), event(3), event(4), event(5, final=True)]
    assert await Script(stored, []).run() == [1, 2, 3, 4, 5]
    assert await Script(stored, []).run(after=3) == [4, 5]


async def test_events_both_stored_and_published_are_sent_once() -> None:
    script = Script([event(1), event(2)], [event(1), event(2), event(3), event(3), event(4, final=True)])
    assert await script.run() == [1, 2, 3, 4]


async def test_a_missed_or_reordered_event_is_read_from_the_database() -> None:
    script = Script([event(1)], [])

    def skips_two() -> RunEvent:
        script.stored += [event(2), event(3)]
        return event(3)

    script._published = iter([skips_two, event(2), event(4, final=True)])
    assert await script.run() == [1, 2, 3, 4]


async def test_a_quiet_period_checks_the_database_and_sends_a_keepalive() -> None:
    script = Script([event(1)], [])

    def nothing_published() -> None:
        script.stored.append(event(2, final=True))

    script._published = iter([None, nothing_published])
    assert await script.run() == [1, "-", "-", 2]


async def test_the_stream_ends_when_the_key_is_revoked() -> None:
    script = Script([event(1)], [])

    def revoke() -> None:
        script.allowed = False

    script._published = iter([event(2), revoke])
    assert await script.run() == [1, 2]


async def test_wire_format() -> None:
    script = Script([event(1, final=True)], [])
    (chunk,) = [c async for c in stream(script, after=0, fetch=script.fetch, allowed=script.is_allowed)]
    fields = dict(line.split(": ", 1) for line in chunk.decode().strip().split("\n"))
    assert (fields["id"], fields["event"]) == ("1", "run.status")
    parsed = RunEvent.model_validate_json(fields["data"])
    assert (parsed.run_id, parsed.seq) == (UUID(str(RUN)), 1)
