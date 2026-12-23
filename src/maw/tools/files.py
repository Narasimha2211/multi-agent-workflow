"""Keeps model-chosen paths inside the workspace's own directory."""

from __future__ import annotations

import uuid
from pathlib import Path

from maw.tools.base import ToolContext, ToolError


def resolve_path(root: Path, context: ToolContext, relative: str) -> Path:
    """Resolve symlinks and ``..`` first, then check the result, so neither can escape."""
    base = root.resolve() / str(uuid.UUID(context.workspace_id))
    try:
        path = (base / relative).resolve()
    except (OSError, ValueError, RuntimeError) as exc:  # e.g. a null byte or a symlink loop
        raise ToolError("invalid path") from exc
    if path == base or not path.is_relative_to(base):
        raise ToolError("path must be a file inside the workspace")
    return path
