"""Stable hashes of JSON data."""

from __future__ import annotations

import hashlib
import json

from pydantic import JsonValue


def json_sha256(value: JsonValue) -> str:
    """SHA-256 of canonical JSON. Key order does not matter; NaN and infinity are rejected."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
