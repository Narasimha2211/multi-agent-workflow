# Design

Approved in Phase 1. `CLAUDE.md` holds the rules; this file holds the behaviour and the phase plan.

## Flow

```
START → load_memory → planner → supervisor
supervisor  → research | writer | finalize (all tasks done)
research    → tool_gate (tool call) | research (invalid call) | reviewer (answer)
tool_gate   → tool_exec (safe or approved) | research (rejected, with feedback)   [interrupts if risky]
tool_exec   → research | tool_gate (a risky call's outcome is unknown: ask a person)
writer      → reviewer
reviewer    → supervisor (approve) | same worker (revise) | human_review (escalate)
human_review→ supervisor (approve) | same worker (reject + feedback) | finalize (reject) [interrupts]
finalize    → save_memory → END
Any node: cap reached → finalize (cancellation is handled by the runner, Phase 4)
```

- `thread_id = run_id`. Tasks run sequentially, so a run has at most one pending approval.
- The planner uses an LLM. The supervisor is deterministic: it picks the next task whose dependencies are done.
- Reviewer routing, first match wins: confidence below the threshold → human; all criteria pass → approve;
  revisions left → revise; otherwise → human.

## Run limits (defaults)

100 steps, 2 revisions per task, 2 human-directed revisions per run, 6 tool calls per task, 100,000 tokens, and
15 active minutes (excluding approval waits). A cap ends the run as `limit_exceeded` with partial results. There is
one exception: at the tool-call cap, the agent must answer with what it has.

## Human approval

1. The interrupt is checkpointed. In one transaction the runner upserts the approval (`dedupe_key`), sets the run
   to `awaiting_approval`, and releases the lease. No worker is held while waiting.
2. Approve/reject is a compare-and-set from `pending`; a second decision gets 409.
3. After commit, `resume_run(run_id, approval_id)` checks the interrupt still matches and resumes with
   `Command(resume={interrupt_id: decision})`.
4. Unanswered approvals expire after 72 hours. Nothing is auto-approved.

## Recovery

- Celery uses `acks_late`. A Postgres lease with an epoch lets one worker own a run; the sweeper re-enqueues
  queued runs that were never picked up, expired leases, and decided but unconsumed approvals.
- Checkpoints use `durability="sync"`. Recover with `invoke(None)`, or the original input if no checkpoint exists.
- Checkpoint writes check the lease just before writing. A write could still slip through in the instant between the
  two; every other worker write is checked under a row lock.
- Temporary errors queue the run again with a growing delay. Five failed attempts without progress, crashes included,
  end the run as `failed`.
- Cancelling a paused or queued run is immediate and supersedes its pending approval. A running one stops before its
  next node.
- Tokens and active time spent by a crashed attempt still count towards the run's limits.
- Tool calls are recorded as `started` before running. After a crash, safe tools retry and risky tools escalate.
- Events are appended to Postgres, then published to Redis. SSE subscribes, replays after `Last-Event-ID`, and
  deduplicates by `seq`.

- A retryable model error propagates out of the graph with the checkpoint intact, so the runner can continue later.
  A permanent one ends the run as `failed`.
- A person settles a risky call with an unknown outcome: approve means it took effect, reject means it did not.
  It is never re-run; the agent may ask for a new call, which needs its own approval.

## HTTP API

- `Authorization: Bearer maw_...`. Keys belong to a workspace and have one role: a submitter submits, cancels, and
  reads; an approver can also decide. Anything in another workspace is a 404. `make api-key` creates keys.
- `Idempotency-Key`: the first request gets 202, a repeat with the same body gets 200 and the same run, and a
  different body gets 409. The hash covers the request as sent, not the server's default limits.
- Submitting, deciding, and cancelling commit first, then enqueue. If enqueueing fails the request still succeeds,
  and the sweeper enqueues the work within about 90 seconds.
- Errors are `{"error": {"code", "message", "request_id"}}`. Lists return `items` and `next_cursor` (pass it as `before`).
- An event stream ends after the run's last event. Reconnecting after that returns 204. It checks for a revoked key
  whenever it is quiet for 15 seconds. If Redis is down, it reads Postgres every 2 seconds instead.
- `/healthz` checks only the process. `/readyz` returns 503 if Postgres or Redis cannot be reached.

## Memory

Postgres `memories` is the source of truth; Chroma is a rebuildable index with one collection per workspace and
embedding version. Memories are saved only from succeeded runs, and a Chroma failure never fails a run.

- Embeddings: all-MiniLM-L6-v2, run locally, so no text leaves the machine. About 80 MB, downloaded once
  (`make embeddings`). It reads the first 256 tokens of a goal.
- A run plans with up to 5 memories with a cosine similarity of at least 0.2. In a small sample, unrelated text
  stayed below 0.13 and related text started at 0.2.
- Saving commits to Postgres under the lease, then indexes. A task that runs every minute indexes what failed, and
  everything after a change of embedding model. `make reindex` rebuilds the index if Chroma loses its data.
- Search results are read back from Postgres by workspace, so a wrong or stale index cannot leak or revive a memory.
- Requests to Chroma time out after 5 seconds. Its client has no timeout by default.

## UI

Streamlit, as a client of the HTTP API only. It holds the API key in the browser session.

- It follows a run over SSE for as long as events arrive, returns after a quiet second so that clicks work, and
  continues from `Last-Event-ID`.
- Goals, results, and tool arguments are untrusted. Images in Markdown are not loaded, because loading one can send
  data to another server. Invisible and text-reversing characters in tool arguments are shown as escapes.

## Demo agents

`maw.demo` replaces only the models, with a fixed script. `scripts/run_demo.py` drives it through the HTTP API with a
submitter key and an approver key. Nothing else imports the package, its worker refuses `MAW_ENV=prod`, and the script
cancels its run if the plan shows that a real model answered.

## Deployment

- One image, not root, with the MiniLM model included. `docker-compose.yml` runs it as `migrate`, `api`, `worker`, `beat`,
  and `ui`. `WORKER_APP=maw.demo.worker` selects the scripted agents.
- Only the worker gets provider keys. The other app services get the shared `MAW_*` settings, and the UI only the API's
  address.
- Redis stores nothing on disk: lost messages are found again by the sweeper.
- Chroma has no login, so its port is not published. Nothing waits for it, because it is optional.
- CI runs the demo inside the containers.

## Future hardening

- **Self-approval**: an approver can decide on runs they submitted themselves. Separating the two needs the
  submitting key stored on the run, and a check in `approvals.decide`. It must hold for a person with two keys too.
- `make revoke-key`. Until then, set `api_keys.revoked_at` with SQL.
- Rate limiting per API key, in Redis.

## Phases

| Phase | Deliverable |
|---|---|
| 2 | Scaffold, settings, schemas, database and migrations, fakes |
| 3 | Graph, agents, tools, and guardrails, unit tested in memory |
| 4 | Celery runner, Postgres checkpoints, leases, HITL resume, crash tests |
| 5 | FastAPI, auth, and SSE |
| 6 | Chroma memory and Streamlit UI |
| 7 | Docker, CI, README, and end-to-end verification |

Ports avoid llm-gateway: API 8100, Chroma 8200 (`make chroma` only), UI 8601, Postgres 5433, Redis 6380.
