from __future__ import annotations

from pydantic import ValidationError

from maw.graph.deps import NodeContext
from maw.graph.guards import can_call_tool
from maw.graph.routing import Decision
from maw.graph.state import PendingTool, State, Update, conversation, dump
from maw.llm.base import Message, ToolCall
from maw.llm.structured import describe_error


def research(state: State, ctx: NodeContext) -> Update:
    """One model turn: either a tool call or the finished answer."""
    # At the cap the tools stay in the request but calls are forbidden, so the model has to answer.
    allowed = can_call_tool(state)
    reply = ctx.meter.call(
        ctx.deps.worker,
        conversation(state),
        tools=ctx.deps.tools.definitions(),
        allow_tool_calls=allowed,
    ).message
    if not reply.tool_calls or not allowed:
        # Unanswered calls would make the conversation invalid, so drop them if a provider ignored the rule.
        final = reply if not reply.tool_calls else Message(role="assistant", content=reply.content)
        return {"messages": [dump(final)], "draft": reply.content, "decision": Decision.ANSWER}

    # Parallel calls are disabled, but every call needs an answer if a model makes several anyway.
    call, *extra = reply.tool_calls
    messages = [reply] + [_answer(other, "Not run: call one tool at a time.") for other in extra]
    counters = {"tool_calls": state["tool_calls"] + 1, "executions": 1}

    tool = ctx.deps.tools.get(call.name)
    if tool is None:
        problem = f"Error: unknown tool. Available tools: {', '.join(ctx.deps.tools.names)}"
    else:
        try:
            args = tool.spec.input_model.model_validate_json(call.arguments_json)
        except ValidationError as exc:
            problem = f"Error: invalid arguments: {describe_error(exc)}"
        else:
            pending = PendingTool(
                execution_id=f"{state['task_id']}-{state['executions'] + 1}",
                call_id=call.id,
                name=call.name,
                args=args.model_dump(mode="json"),
                risk=tool.spec.risk,
                outcome_unknown=False,
            )
            return counters | {
                "messages": [dump(message) for message in messages],
                "pending_tool": pending,
                "grant": None,
                "decision": Decision.CALL_TOOL,
            }
    messages.append(_answer(call, problem))
    return counters | {"messages": [dump(message) for message in messages], "decision": Decision.RETRY}


def _answer(call: ToolCall, content: str) -> Message:
    return Message(role="tool", tool_call_id=call.id, content=content)
