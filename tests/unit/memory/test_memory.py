from __future__ import annotations

import json
from uuid import uuid4

import httpx2
import openai

from maw.db.session import create_sync_engine
from maw.memory.chroma import memory_id
from maw.memory.embeddings import LocalEmbeddings, OpenAIEmbeddings
from maw.memory.factory import create_embeddings, create_memory
from maw.settings import Settings
from maw.worker import tasks
from maw.worker.celery_app import create_app


def test_the_same_text_has_the_same_id_within_a_workspace() -> None:
    workspace = uuid4()
    assert memory_id(workspace, "The  Launch\nis Friday") == memory_id(workspace, "the launch is friday")
    assert memory_id(workspace, "The launch is Friday") != memory_id(workspace, "The launch is Monday")
    assert memory_id(workspace, "x") != memory_id(uuid4(), "x")


def test_nothing_connects_or_loads_at_startup() -> None:
    """Connections are blocked here, and the model would take a download."""
    settings = Settings()
    assert isinstance(create_embeddings(settings), LocalEmbeddings)
    create_memory(settings, create_sync_engine(settings))


def test_openai_embeddings_keep_the_order_and_cut_long_text() -> None:
    sent: list[dict[str, object]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        data = [{"object": "embedding", "index": i, "embedding": [float(i)]} for i in (1, 0)]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return httpx2.Response(200, json={"object": "list", "model": "m", "data": data, "usage": usage})

    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    embeddings = OpenAIEmbeddings(openai.OpenAI(api_key="k", http_client=http))
    assert embeddings.embed(["a", "b" * 50_000]) == [[0.0], [1.0]]
    (request,) = sent
    assert isinstance(request["input"], list)
    assert [len(text) for text in request["input"]] == [1, 8_000]


def test_pending_memories_are_indexed_periodically() -> None:
    schedule = create_app(Settings()).conf.beat_schedule
    assert schedule["index-memories"]["task"] == tasks.index_memories.name
