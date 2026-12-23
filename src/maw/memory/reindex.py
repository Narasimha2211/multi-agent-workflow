"""Rebuilds the Chroma index from Postgres. Run it if Chroma lost its data."""

from __future__ import annotations

from maw.db.session import create_sync_engine
from maw.memory.factory import create_memory
from maw.settings import get_settings

if __name__ == "__main__":
    settings = get_settings()
    print(f"indexed {create_memory(settings, create_sync_engine(settings)).rebuild()} memories")
