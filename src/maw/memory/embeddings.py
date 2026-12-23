"""Embedding models. Run this module to download the local one ahead of time."""

from __future__ import annotations

import fcntl
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Protocol

import openai
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2


class Embeddings(Protocol):
    @property
    def version(self) -> str:
        """Names the model. It is part of the Chroma collection name, so vectors from two models never mix."""
        ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one unit-length vector per text, in order."""
        ...


class LocalEmbeddings:
    """all-MiniLM-L6-v2 on the CPU. No key, and no text leaves the machine. Reads the first 256 tokens."""

    version = "minilm-l6-v2"
    dimension = 384

    def __init__(self) -> None:
        self._model: ONNXMiniLM_L6_V2 | None = None
        self._lock = Lock()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(x) for x in vector] for vector in self._load()(list(texts))]

    def _load(self) -> ONNXMiniLM_L6_V2:
        """The first use on a machine downloads about 80 MB. Chroma checks its SHA-256."""
        with self._lock:
            if self._model is None:
                model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
                folder = Path(model.DOWNLOAD_PATH)
                folder.mkdir(parents=True, exist_ok=True)
                # Two workers starting together must not write the same download.
                with (folder / ".lock").open("w") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    model(["load"])
                self._model = model
            return self._model


class OpenAIEmbeddings:
    version = "openai-3-small"
    dimension = 1_536

    # The model reads at most 8,192 tokens. A character is at most about one token.
    MAX_CHARS = 8_000

    def __init__(self, client: openai.OpenAI) -> None:
        self._client = client

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model="text-embedding-3-small", input=[text[: self.MAX_CHARS] for text in texts]
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


if __name__ == "__main__":
    LocalEmbeddings().embed(["hello"])
    print("The MiniLM model is ready.")
