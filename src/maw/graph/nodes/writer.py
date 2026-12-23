from __future__ import annotations

from maw.graph.deps import NodeContext
from maw.graph.state import State, Update, conversation, dump


def writer(state: State, ctx: NodeContext) -> Update:
    reply = ctx.meter.call(ctx.deps.worker, conversation(state)).message
    return {"messages": [dump(reply)], "draft": reply.content}
