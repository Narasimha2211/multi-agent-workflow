from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pydantic import Field

from maw.schemas.base import StrictModel
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext, ToolError, ToolSpec
from maw.tools.files import resolve_path

MAX_READ_BYTES = 200_000
MAX_WRITE_CHARS = 100_000


class ReadFileInput(StrictModel):
    path: str = Field(min_length=1, max_length=300, description="Path relative to the workspace.")


class ReadFileOutput(StrictModel):
    content: str
    truncated: bool


class ReadFile:
    spec = ToolSpec(
        name="read_file",
        description=(
            "Read a UTF-8 text file from the workspace. The path is relative, such as 'reports/q3.md'. "
            "Files outside the workspace cannot be read. Long files are cut off, and 'truncated' says so."
        ),
        input_model=ReadFileInput,
        output_model=ReadFileOutput,
        risk=RiskLevel.SAFE,
        timeout_s=5.0,
    )

    def __init__(self, root: Path) -> None:
        self._root = root

    def run(self, args: ReadFileInput, context: ToolContext) -> ReadFileOutput:
        path = resolve_path(self._root, context, args.path)
        if not path.is_file():  # also refuses devices and pipes, which could block forever
            raise ToolError(f"no such file: {args.path}")
        try:
            with path.open("rb") as file:
                data = file.read(MAX_READ_BYTES + 1)
        except OSError as exc:
            raise ToolError(f"cannot read {args.path}: {exc.strerror}") from exc
        if b"\0" in data:
            raise ToolError(f"{args.path} is not a text file")
        text = data[:MAX_READ_BYTES].decode(errors="replace")
        return ReadFileOutput(content=text, truncated=len(data) > MAX_READ_BYTES)


class WriteFileInput(StrictModel):
    path: str = Field(min_length=1, max_length=300, description="Path relative to the workspace.")
    content: str = Field(max_length=MAX_WRITE_CHARS, description="The complete file content.")
    overwrite: bool = Field(description="Whether an existing file may be replaced.")


class WriteFileOutput(StrictModel):
    path: str
    bytes_written: int


class WriteFile:
    spec = ToolSpec(
        name="write_file",
        description=(
            "Write a UTF-8 text file in the workspace, creating folders as needed. It replaces the whole "
            "file, so always send the complete content. It fails if the file exists and 'overwrite' is false."
        ),
        input_model=WriteFileInput,
        output_model=WriteFileOutput,
        risk=RiskLevel.RISKY,
        timeout_s=10.0,
    )

    def __init__(self, root: Path) -> None:
        self._root = root

    def run(self, args: WriteFileInput, context: ToolContext) -> WriteFileOutput:
        path = resolve_path(self._root, context, args.path)
        data = args.content.encode()
        temporary: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file first, so a crash never leaves a half-written file in place.
            descriptor, temporary = tempfile.mkstemp(dir=path.parent)
            with os.fdopen(descriptor, "wb") as file:
                file.write(data)
            if args.overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)  # fails if the file exists, with no gap between check and write
        except FileExistsError as exc:
            raise ToolError(f"{args.path} already exists") from exc
        except OSError as exc:
            raise ToolError(f"cannot write {args.path}: {exc.strerror}") from exc
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        return WriteFileOutput(path=args.path, bytes_written=len(data))
