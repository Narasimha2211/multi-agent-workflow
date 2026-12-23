"""Runs one runner call in its own process, so a test can let it die.

Arguments: DIRECTORY ACTION RUN_ID [APPROVAL_ID]
"""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import UUID

from maw.runtime.container import create_runtime
from maw.settings import get_settings
from tests.fakes import NullMemory
from tests.integration.rules import rule_agents

if __name__ == "__main__":
    directory, action, *ids = sys.argv[1:]
    crash_tool = action == "resume"
    runtime = create_runtime(
        get_settings(), rule_agents(Path(directory), crash_tool=crash_tool), memory=NullMemory()
    )
    print(getattr(runtime.runner, action)(*map(UUID, ids)))
