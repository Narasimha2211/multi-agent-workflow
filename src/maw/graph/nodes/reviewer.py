from __future__ import annotations

from maw.graph.deps import NodeContext, emit
from maw.graph.routing import Decision, judge
from maw.graph.state import State, Update, conversation, current_task, dump
from maw.llm.base import Message
from maw.llm.prompts import REVIEWER_SYSTEM, review_prompt, revision_prompt
from maw.llm.structured import request_structured
from maw.schemas.events import ReviewCompleted
from maw.schemas.review import Review


def reviewer(state: State, ctx: NodeContext) -> Update:
    task = current_task(state)
    messages = conversation(state)
    evidence = [message.content for message in messages if message.role == "tool"]
    review = request_structured(
        ctx.meter,
        ctx.deps.reviewer,
        [
            Message(role="system", content=REVIEWER_SYSTEM),
            Message(role="user", content=review_prompt(task, messages[1].content, state["draft"], evidence)),
        ],
        schema=Review,
        tool_name="submit_review",
        description="Submit a verdict on every acceptance criterion, your confidence, and feedback.",
        check=lambda result: result.check_covers(task),
    )
    emit(ReviewCompleted(task_id=task.id, revision=state["revisions"], review=review))
    decision = judge(state, review)
    update: Update = {"review": dump(review), "decision": decision, "approved_by": "reviewer"}
    if decision is Decision.REVISE:
        feedback = Message(role="user", content=revision_prompt(review.feedback, from_human=False))
        update |= {"messages": [dump(feedback)], "revisions": state["revisions"] + 1}
    return update
