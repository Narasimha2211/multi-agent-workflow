"""Model differences that change how a request is built."""

from __future__ import annotations

import re

# First version of each Claude line that rejects forced ``tool_choice`` with a 400. Haiku still accepts it.
_FORCING_REMOVED_IN = {"opus": (5, 5), "sonnet": (5, 5), "fable": (5, 1), "mythos": (5, 1)}
_CLAUDE = re.compile(r"claude-(?P<line>[a-z]+)-(?P<major>\d{1,2})(?:-(?P<minor>\d{1,2}))?(?!\d)")


def supports_forced_tool_choice(model: str) -> bool:
    """Whether ``tool_choice`` may name a tool.

    False for unrecognized Claude names, such as gateway aliases: ``auto`` works on every model.
    """
    if "claude" not in model:
        return True
    match = _CLAUDE.search(model)
    if match is None:
        return False
    if match["line"] == "haiku":
        return True
    removed_in = _FORCING_REMOVED_IN.get(match["line"])
    return removed_in is not None and (int(match["major"]), int(match["minor"] or 0)) < removed_in
