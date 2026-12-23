"""Turns API data into text that is safe to show. Goals, results, and tool arguments are untrusted."""

from __future__ import annotations

import json
from collections.abc import Mapping

from pydantic import JsonValue

from maw.schemas.enums import RunStatus
from maw.schemas.events import (
    ApprovalRequested,
    ApprovalResolved,
    MemoryRetrieved,
    NodeFinished,
    NodeStarted,
    PlanCreated,
    ReviewCompleted,
    RunEvent,
    RunStatusChanged,
    ToolFinished,
    ToolStarted,
)

STATUS_ICONS = {
    RunStatus.QUEUED: "⏳",
    RunStatus.RUNNING: "🔄",
    RunStatus.AWAITING_APPROVAL: "✋",
    RunStatus.SUCCEEDED: "✅",
    RunStatus.FAILED: "❌",
    RunStatus.LIMIT_EXCEEDED: "🛑",
    RunStatus.CANCELLED: "🚫",
    RunStatus.EXPIRED: "⌛",
}


def status_label(status: RunStatus) -> str:
    return f"{STATUS_ICONS[status]} {status.value.replace('_', ' ')}"


def without_images(markdown: str) -> str:
    """Browsers load images by themselves, so an injected one could send data to its server unasked."""
    return markdown.replace("![", "!\\[")


def visible_json(value: Mapping[str, JsonValue]) -> str:
    """JSON in which nothing can hide: invisible and text-reversing characters are shown as escapes."""
    text = json.dumps(value, indent=2, ensure_ascii=False)
    return "".join(c if c.isprintable() or c == "\n" else f"\\u{ord(c):04x}" for c in text)


def shorten(text: str, length: int = 90) -> str:
    line = " ".join(text.split())
    return line if len(line) <= length else f"{line[: length - 1]}…"


def describe(event: RunEvent) -> str | None:
    """One line for the timeline, or None if the event is not interesting on its own."""
    match event.data:
        case RunStatusChanged(status=status, error=error):
            return f"{status_label(status)}{f': {error}' if error else ''}"
        case NodeStarted(node=node):
            return f"▶ {node.replace('_', ' ')}"
        case NodeFinished():
            return None
        case MemoryRetrieved(memory_ids=ids):
            return f"🧠 {len(ids)} related {'memory' if len(ids) == 1 else 'memories'} found" if ids else None
        case PlanCreated(plan=plan):
            tasks = "".join(f"\n    {n}. {task.objective}" for n, task in enumerate(plan.tasks, 1))
            return f"📋 Plan: {plan.summary}{tasks}"
        case ToolStarted(tool_name=name, risk=risk):
            return f"🔧 {name} started ({risk.value})"
        case ToolFinished(status=status, duration_ms=ms, error=error):
            return f"🔧 tool {status.value} after {ms / 1000:.1f}s{f': {error}' if error else ''}"
        case ReviewCompleted(task_id=task_id, review=review):
            passed = sum(result.passed for result in review.criteria)
            return (
                f"🔍 Review of {task_id}: {passed} of {len(review.criteria)} criteria passed, "
                f"{review.confidence:.0%} confident"
            )
        case ApprovalRequested(kind=kind):
            return f"✋ Approval needed ({kind.value.replace('_', ' ')})"
        case ApprovalResolved(status=status):
            return f"✋ Approval {status.value}"
