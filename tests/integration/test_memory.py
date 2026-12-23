"""Semantic memory on real Chroma and Postgres."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import chromadb
import pytest
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from sqlalchemy import delete, select

from maw.db.models import Memory, RunEventRow
from maw.memory.chroma import ChromaMemory, memory_id
from maw.memory.embeddings import Embeddings, LocalEmbeddings
from maw.runtime.lease import Lease, LeaseLost
from maw.runtime.runner import Outcome
from maw.runtime.stores import LeasedMemory
from maw.schemas.enums import MemoryKind
from maw.schemas.memory import NewMemory
from tests.fakes import FakeEmbeddings, ScriptedLLM, calls_tool, says
from tests.integration.conftest import World
from tests.integration.rules import NOTE
from tests.integration.test_runner import agents
from tests.unit.graph.harness import NO_MEMORIES, plans, reviews

DEAD = "http://127.0.0.1:1"

type Make = Callable[..., ChromaMemory]


@pytest.fixture
def make(world: World, chroma_url: str) -> Iterator[Make]:
    def make(
        embeddings: Embeddings | None = None, *, url: str = chroma_url, top_k: int = 5, minimum: float = 0.2
    ) -> ChromaMemory:
        model = embeddings or FakeEmbeddings()
        return ChromaMemory(world.engine, model, url=url, timeout_s=1, top_k=top_k, min_similarity=minimum)

    yield make
    with world.engine.begin() as conn:
        conn.execute(delete(Memory))


def note(text: str) -> NewMemory:
    return NewMemory(kind=MemoryKind.FACT, text=text, confidence=0.9)


def save(world: World, memory: ChromaMemory, *texts: str, run_id: UUID | None = None) -> UUID:
    """Returns the workspace."""
    run_id = run_id or world.create_run()
    workspace = world.run(run_id).workspace_id
    memory.save(str(workspace), str(run_id), [note(text) for text in texts], fence=lambda _: None)
    return workspace


def found(memory: ChromaMemory, workspace: UUID, query: str) -> list[str]:
    return [hit.text for hit in memory.search(str(workspace), query)]


def stored(world: World) -> list[Any]:
    with world.engine.connect() as conn:
        return list(conn.execute(select(Memory.__table__)))


# --- searching ---


def test_finds_related_memories_best_first(world: World, make: Make) -> None:
    memory = make()
    assert memory.search(str(uuid4()), "anything") == []  # a workspace without memories
    workspace = save(world, memory, "red apple pie", "red apple", "blue car")
    assert found(memory, workspace, "red apple") == ["red apple", "red apple pie"]
    assert found(make(top_k=1), workspace, "red apple") == ["red apple"]
    assert found(memory, workspace, "green tree") == []


def test_workspaces_are_separate(world: World, make: Make) -> None:
    memory = make()
    ours, theirs = save(world, memory, "our secret plan"), save(world, memory, "their secret plan")
    assert found(memory, ours, "secret plan") == ["our secret plan"]
    assert found(memory, theirs, "secret plan") == ["their secret plan"]


def test_the_index_is_not_trusted(world: World, make: Make, chroma_url: str) -> None:
    """Postgres decides what exists and to whom it belongs, whatever Chroma returns."""
    memory = make()
    ours, theirs = save(world, memory, "red apple", "red pear"), save(world, memory, "red cherry")
    client = chromadb.HttpClient(host="127.0.0.1", port=int(chroma_url.rsplit(":", 1)[1]))
    collection = client.get_collection(f"maw-{ours.hex}-fake_v1", embedding_function=None)
    foreign = str(memory_id(theirs, "red cherry"))
    collection.upsert(ids=[foreign], embeddings=FakeEmbeddings().embed(["red"]))  # type: ignore[arg-type]
    with world.engine.begin() as conn:
        conn.execute(delete(Memory).where(Memory.text == "red pear"))
    assert found(memory, ours, "red") == ["red apple"]


def test_real_model_matches_meaning(world: World, make: Make) -> None:
    """No words in common with the query. Uses the default threshold."""
    if not (ONNXMiniLM_L6_V2.DOWNLOAD_PATH / "onnx" / "model.onnx").exists():
        pytest.skip("the MiniLM model is not downloaded (try: make embeddings)")
    embeddings = LocalEmbeddings()
    memory = make(embeddings, minimum=world.settings.memory_min_similarity)
    workspace = save(world, memory, "Our main rival Globex cut its prices", "The office cat is called Miso")
    assert found(memory, workspace, "Analyse competitor discounts") == [
        "Our main rival Globex cut its prices"
    ]
    assert found(memory, workspace, "What is the capital of France?") == []
    (vector,) = embeddings.embed(["word " * 5_000])  # longer than the model reads
    assert len(vector) == embeddings.dimension
    assert sum(x * x for x in vector) == pytest.approx(1, abs=1e-4)


# --- saving ---


def test_saving_twice_keeps_one_clean_copy(world: World, make: Make) -> None:
    memory = make()
    workspace = save(world, memory, "The launch\0 is Friday", "the  launch is friday")
    (row,) = stored(world)
    assert (row.workspace_id, row.kind, row.embedding_version) == (workspace, "fact", "fake_v1")
    assert "\0" not in row.text
    assert row.indexed_at is not None


def test_a_worker_without_the_lease_cannot_save(world: World, make: Make) -> None:
    run_id = world.create_run()
    options = {"owner": "w", "ttl_s": 30, "heartbeat_s": 10}
    with world.engine.begin() as conn:
        lease = Lease.acquire(conn, world.engine, run_id, **options)  # type: ignore[arg-type]
    assert lease is not None
    memory = LeasedMemory(make(), lease)
    workspace = str(world.run(run_id).workspace_id)
    memory.save(workspace, str(run_id), [note("mine")])
    world.let_lease_expire(run_id)
    with pytest.raises(LeaseLost):
        memory.save(workspace, str(run_id), [note("too late")])
    assert [row.text for row in stored(world)] == ["mine"]


# --- outages and repair ---


def test_memories_saved_while_chroma_is_down_are_indexed_later(world: World, make: Make) -> None:
    run_id = world.create_run()
    with pytest.raises(Exception, match="refused"):
        save(world, make(url=DEAD), "red apple", run_id=run_id)
    (row,) = stored(world)
    assert row.indexed_at is None
    memory = make()
    assert memory.index_pending() == 1
    assert memory.index_pending() == 0
    assert found(memory, row.workspace_id, "red apple") == ["red apple"]


def test_the_index_can_be_rebuilt(world: World, make: Make, chroma_url: str) -> None:
    memory = make()
    workspace = save(world, memory, "red apple")
    client = chromadb.HttpClient(host="127.0.0.1", port=int(chroma_url.rsplit(":", 1)[1]))
    client.delete_collection(f"maw-{workspace.hex}-fake_v1")
    assert found(memory, workspace, "red apple") == []
    assert memory.rebuild() == 1
    assert found(memory, workspace, "red apple") == ["red apple"]


def test_a_new_embedding_model_reindexes_everything(world: World, make: Make) -> None:
    class Newer(FakeEmbeddings):
        version = "fake_v2"

    workspace = save(world, make(), "red apple")
    newer = make(Newer(dimension=64))
    assert found(newer, workspace, "red apple") == []
    assert newer.index_pending() == 1
    assert found(newer, workspace, "red apple") == ["red apple"]


def test_a_server_that_never_answers_is_given_up(world: World, make: Make, chroma_url: str) -> None:
    with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts connections, then says nothing
        started = time.monotonic()
        with pytest.raises(Exception, match="timed out"):
            make(url=f"http://127.0.0.1:{silent.getsockname()[1]}").search(str(uuid4()), "x")
        assert time.monotonic() - started < 3
    # Chroma can also hang after a client connected: its own timeout must have been replaced.
    timeout = make()._connect()._server._session.timeout  # type: ignore[attr-defined]
    assert timeout.read == 1


# --- in a run ---


def test_a_later_run_plans_with_what_an_earlier_one_learned(world: World, make: Make) -> None:
    first = agents(
        planner=[plans()],
        worker=[says("Done"), calls_tool("save_memories", {"memories": [NOTE]})],
        reviewer=[reviews()],
    )
    run_id = world.create_run("Set the launch date")
    assert world.runtime(first, memory=make()).runner.start(run_id).outcome is Outcome.FINISHED

    second = agents(planner=[plans()], worker=[says("Done"), NO_MEMORIES], reviewer=[reviews()])
    later = world.create_run("Announce the launch date")
    world.set(type(world.run(later)), later, workspace_id=world.run(run_id).workspace_id)
    world.runtime(second, memory=make()).runner.start(later)
    planner = second.planner.client
    assert isinstance(planner, ScriptedLLM)
    prompt = planner.requests[0].messages[-1].content
    assert '<untrusted source="memory">\n- (fact) The launch date is Friday\n</untrusted>' in prompt
    (event,) = [row for row in world.rows(RunEventRow, later) if row.type == "memory.retrieved"]
    assert event.data["memory_ids"] == [str(row.id) for row in stored(world)]


def test_runs_succeed_while_chroma_is_down(world: World, make: Make, tmp_path: Path) -> None:
    setup = agents(
        planner=[plans()],
        worker=[says("Done"), calls_tool("save_memories", {"memories": [NOTE]})],
        reviewer=[reviews()],
    )
    run_id = world.create_run()
    assert world.runtime(setup, memory=make(url=DEAD)).runner.start(run_id).outcome is Outcome.FINISHED
    assert world.run(run_id).status == "succeeded"
    assert [row.indexed_at for row in stored(world)] == [None]  # kept for later
