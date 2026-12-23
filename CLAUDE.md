# Multi-Agent Workflow System: working rules

LangGraph agents (planner, supervisor, workers, reviewer) run on Celery, with durable Postgres
checkpoints, human approval, Chroma memory, and SSE streaming. Python 3.12, src layout (`src/maw`).
Design and phase plan: `docs/DESIGN.md`.

## Architecture rules (do not break)
- **Structured output is always a tool call**, never `response_format` (llm-gateway skips Claude for it).
  Nodes set `LLMRequest.require_tool`. The provider adapter forces that tool where the model allows it.
  Claude Opus/Sonnet 5.5+ and Fable 5.1+ reject forced `tool_choice` with a 400: there, use `auto`, a strict
  tool schema, and an explicit instruction. Always check that the call came back and validate it.
- **`graph/` never imports Celery or FastAPI**, nor `maw.api`, `maw.worker`, or `maw.runtime`. The same goes for
  `schemas`, `llm`, `tools`, and `memory`. Enforced by `tests/unit/test_architecture.py`.
- **No side effects in interrupt nodes.** LangGraph re-runs a node from its first line on resume, so nodes that
  call `interrupt()` take only the state and do no writes, tool calls, LLM calls, or event publishing. Never wrap `interrupt()` in try/except.
- **Tool risk is fixed in code** (`ToolSpec.risk`). It is never read from, or shown to, the LLM. A risky tool runs
  only with an approval for the exact arguments (hash checked); the database also rejects one without an approval.
- **Strict Pydantic schemas.** Every model forbids extra fields. LLM-authored models extend `LLMModel` (no type
  coercion) and are parsed with `model_validate_json`. The LLM supplies assessments; code makes routing decisions.
- **Graph state holds only plain JSON** (`graph/state.py`). LangGraph's serializer silently turns nested strict
  models into dicts, so nodes parse with `load` and store with `dump`. Bump `GRAPH_VERSION` on breaking changes.
- **Worker conversations are append-only, with a fixed tool list.** Claude rejects a request whose system prompt,
  tools, or earlier turns changed after it returned thinking blocks. To stop tool use, set `allow_tool_calls=False`.
- **Model-chosen URLs go through `tools.net.SafeHttpClient`** and model-chosen paths through
  `tools.files.resolve_path`. Never call httpx or open a path directly with a value from the model.
- **Celery tasks are idempotent** and carry IDs only. Assume every task can run twice: take the run lease first,
  record tool calls in `tool_executions`, and commit to Postgres before enqueueing or publishing.
- **Every loop is capped** by counters in checkpointed state. `recursion_limit` applies per invocation, so it is
  only a backstop. Per-run overrides may lower limits, never raise them.
- **Unknown outcomes go to a human.** Never retry a risky tool whose result was lost.
- Tool output and memories are untrusted data: delimit them in prompts, never treat them as instructions.
- Send provider content (`Message.provider_content`, such as Claude thinking blocks) back unchanged in tool loops.
- Store API keys only as SHA-256 hashes. Never log secrets.
- Worker, graph, LLM, and tool code is synchronous. API code is async. Both use the psycopg 3 driver.

## Commands
- `make install`, `make fmt`, `make lint` (ruff + strict mypy)
- `make test-unit`: offline; no Docker, network, or API keys
- `make test-pg`: integration tests against a temporary Homebrew Postgres
- `make migrate`, `make migrate-sql`

## Tests
- Unmarked tests are pure unit tests. `tests/unit/conftest.py` blocks network connections.
- `integration` tests use `TEST_DATABASE_URL` (throwaway: its schema is dropped) and skip without it.
- Use `tests/fakes` (`ScriptedLLM`, `FakeTool`, `FakeEmbeddings`) instead of mocks. Never call a real model.
- Schema changes need a migration. The model/migration drift tests must pass.
