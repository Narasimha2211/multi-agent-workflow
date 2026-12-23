"""Interrupt node: LangGraph re-runs it from the top on resume, so it only reads state. See CLAUDE.md."""

from __future__ import annotations

from langgraph.types import interrupt

from maw.graph.routing import Decision
from maw.graph.state import PendingTool, State, ToolGrant, Update, dump, pending_tool
from maw.llm.base import Message
from maw.schemas.approval import ApprovalDecision, ToolCallApproval, UnknownOutcomeApproval
from maw.schemas.enums import RiskLevel


def tool_gate(state: State) -> Update:
    """Pause until a human decides on a risky call, or says what happened to one whose result was lost."""
    pending = pending_tool(state)
    if pending["risk"] == RiskLevel.SAFE and not pending["outcome_unknown"]:
        return {"decision": Decision.RUN_TOOL}

    kind = UnknownOutcomeApproval if pending["outcome_unknown"] else ToolCallApproval
    payload = kind.for_call(
        task_id=state["task_id"] or "",
        tool_call_id=pending["execution_id"],
        tool_name=pending["name"],
        args=pending["args"],
    )
    decision = ApprovalDecision.model_validate(interrupt(dump(payload)))
    note = f" They said: {decision.feedback}" if decision.feedback else ""

    if pending["outcome_unknown"]:
        verdict = "did take effect" if decision.approved else "did not take effect"
        return _answer(pending, f"The result was lost, but a person confirmed that the call {verdict}.{note}")
    if not decision.approved:
        return _answer(pending, f"A person rejected this call, so it was not run.{note}")
    grant = ToolGrant(
        execution_id=pending["execution_id"],
        approval_id=str(decision.approval_id),
        args_hash=decision.args_hash,
    )
    return {"grant": grant, "decision": Decision.RUN_TOOL}


def _answer(pending: PendingTool, content: str) -> Update:
    message = Message(role="tool", tool_call_id=pending["call_id"], content=content)
    return {"messages": [dump(message)], "pending_tool": None, "decision": Decision.CONTINUE}
