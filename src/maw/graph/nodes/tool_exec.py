from __future__ import annotations

from maw.graph.deps import NodeContext, emit
from maw.graph.routing import Decision
from maw.graph.state import PendingTool, State, ToolGrant, Update, dump, pending_tool
from maw.hashing import json_sha256
from maw.llm.base import Message
from maw.llm.prompts import tool_result
from maw.schemas.enums import RiskLevel, RunStatus, ToolExecutionStatus
from maw.schemas.events import ToolFinished, ToolStarted
from maw.tools.base import ToolContext
from maw.tools.executor import ToolResult
from maw.tools.ledger import ToolCallRecord


def tool_exec(state: State, ctx: NodeContext) -> Update:
    """Run the pending call. The only place a tool runs, so the approval check lives here too."""
    pending = pending_tool(state)
    tool = ctx.deps.tools.get(pending["name"])
    if tool is None:
        return _refuse(f"tool {pending['name']} is no longer available")
    spec = tool.spec
    args_hash = json_sha256(pending["args"])
    grant = state["grant"]
    # The registry decides what is risky, not the copy in the state.
    if spec.risk is RiskLevel.RISKY and not _covers(grant, pending, args_hash):
        return _refuse(f"{spec.name} has no approval for these exact arguments")

    record = ToolCallRecord(
        run_id=state["run_id"],
        execution_id=pending["execution_id"],
        task_id=state["task_id"] or "",
        tool_name=spec.name,
        risk=spec.risk,
        args=pending["args"],
        args_hash=args_hash,
        approval_id=grant["approval_id"] if grant and spec.risk is RiskLevel.RISKY else None,
    )
    prior = ctx.deps.ledger.begin(record)
    if prior is not None and prior.result is not None:
        result = prior.result  # finished before a crash, but the checkpoint was lost
    elif prior is not None and spec.risk is RiskLevel.RISKY:
        result = ToolResult(
            status=ToolExecutionStatus.UNKNOWN, error="the worker stopped before recording the result"
        )
        ctx.deps.ledger.finish(record, result)
    else:
        emit(
            ToolStarted(
                task_id=record.task_id,
                tool_call_id=record.execution_id,
                tool_name=spec.name,
                risk=spec.risk,
            )
        )
        context = ToolContext(
            run_id=state["run_id"], workspace_id=state["workspace_id"], execution_id=record.execution_id
        )
        result = ctx.deps.executor.execute(tool, pending["args"], context)
        ctx.deps.ledger.finish(record, result)
    emit(
        ToolFinished(
            tool_call_id=record.execution_id,
            status=result.status,
            duration_ms=result.duration_ms,
            error=result.error,
        )
    )

    if result.status is ToolExecutionStatus.UNKNOWN:
        return {
            "pending_tool": {**pending, "outcome_unknown": True},
            "grant": None,
            "decision": Decision.ASK_OUTCOME,
        }
    content = tool_result(spec.name, result.output if result.output is not None else {"error": result.error})
    message = Message(role="tool", tool_call_id=pending["call_id"], content=content)
    return {
        "messages": [dump(message)],
        "pending_tool": None,
        "grant": None,
        "decision": Decision.CONTINUE,
    }


def _covers(grant: ToolGrant | None, pending: PendingTool, args_hash: str) -> bool:
    return (
        grant is not None
        and grant["execution_id"] == pending["execution_id"]
        and grant["args_hash"] == args_hash
    )


def _refuse(reason: str) -> Update:
    return {"outcome": RunStatus.FAILED, "error": reason}
