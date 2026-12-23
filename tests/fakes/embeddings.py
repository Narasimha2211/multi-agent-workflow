"""Offline embeddings where texts that share words are similar."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence


class FakeEmbeddings:
    """Implements ``Embeddings`` with a hashed bag of words. SHA-256 keeps it stable across processes."""

    version = "fake_v1"

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(tuple(texts))
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"\w+", text.lower()) or [""]:
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:8]) % self.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector]
