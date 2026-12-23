"""Interrupt node: LangGraph re-runs it from the top on resume, so it only reads state. See CLAUDE.md."""

from __future__ import annotations

from langgraph.types import interrupt

from maw.graph.guards import can_revise_for_human
from maw.graph.routing import Decision
from maw.graph.state import State, Update, dump, load
from maw.llm.base import Message
from maw.llm.prompts import revision_prompt
from maw.schemas.approval import ApprovalDecision, ReviewApproval
from maw.schemas.enums import RunStatus
from maw.schemas.review import Review


def human_review(state: State) -> Update:
    """Pause until a human accepts the draft, sends it back with feedback, or ends the run."""
    payload = ReviewApproval(
        task_id=state["task_id"] or "",
        revision=state["revisions"],
        output=state["draft"],
        review=load(Review, state["review"]),
    )
    decision = ApprovalDecision.model_validate(interrupt(dump(payload)))
    if decision.approved:
        return {"decision": Decision.APPROVE, "approved_by": "human"}
    if decision.feedback is None:
        return {"outcome": RunStatus.FAILED, "error": f"a person rejected task '{state['task_id']}'"}
    if not can_revise_for_human(state):
        return {"outcome": RunStatus.LIMIT_EXCEEDED, "error": "human-directed revision limit reached"}
    feedback = Message(role="user", content=revision_prompt(decision.feedback, from_human=True))
    return {
        "messages": [dump(feedback)],
        "revisions": state["revisions"] + 1,
        "human_revisions": 1,
        "decision": Decision.REVISE,
    }
