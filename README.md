# Multi-Agent Workflow System

[![CI](https://github.com/Narasimha2211/multi-agent-workflow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Narasimha2211/multi-agent-workflow/actions/workflows/ci.yml)

Give it a goal. A planner splits it into tasks, workers complete them with tools, a reviewer checks each result, and
a person approves anything risky before it happens. Runs survive crashes, stream live, and cannot loop forever.

Built with LangGraph, FastAPI, Celery, Postgres, Redis, Chroma, and Streamlit. Works with Claude, OpenAI, and Gemini models.

**Try it without API keys**: `make demo` runs a complete workflow with scripted agents on the real stack.

| A risky step waits for a person | Then the run finishes |
|---|---|
| ![The approval page: the agent asks to run write_file, with its exact arguments](docs/images/approval.png) | ![The finished run: the result and a timeline of every step](docs/images/result.png) |

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP + SSE| API[FastAPI]
    API -->|runs, approvals, events| PG[(Postgres<br/>source of truth)]
    API -->|enqueue IDs| RD[(Redis<br/>queue + live events)]
    RD --> W[Celery workers<br/>LangGraph]
    BEAT[Celery beat<br/>sweeper] --> RD
    W -->|checkpoints, tool ledger,<br/>events, memories| PG
    W -->|live events| RD
    W -.->|optional| CH[(Chroma<br/>memory index)]
    W --> LLM[Claude / OpenAI / Gemini<br/>or llm-gateway]
    W --> T[Tools: search, HTTP,<br/>files, calculator]
```

One run moves through this graph. The dashed steps pause the run until a person decides.

```mermaid
flowchart TD
    S([goal]) --> LM[load memory] --> P[planner] --> SV{supervisor}
    SV -->|next task| R[research]
    SV -->|next task| WR[writer]
    R -->|tool call| G{tool gate}
    G -->|safe or approved| X[run tool] --> R
    G -.->|risky| H1[/person decides/]
    H1 -.-> G
    R -->|answer| RV{reviewer}
    WR --> RV
    RV -->|passes| SV
    RV -->|revise| R
    RV -->|revise| WR
    RV -.->|unsure, or no revisions left| H2[/person decides/]
    H2 -.-> SV
    SV -->|all done, or a limit is reached| F[finalize] --> SM[save memory] --> E([result])
```

## Quickstart

### Demo: no Docker and no API keys

Needs [uv](https://docs.astral.sh/uv/), and on macOS `brew install postgresql@15 redis`.

```bash
make install
make demo                # temporary servers, removed afterwards
make demo ARGS=--ask     # decide the approval yourself
```

It submits a goal, stops when the agent wants to write a file, shows that a submitter key cannot approve it, approves
it with an approver key, resumes from the checkpoint, and prints the result. Only the models are scripted; the API,
worker, database, queue, and tools are real.

### Docker, with scripted agents

```bash
WORKER_APP=maw.demo.worker docker compose up --build -d
docker compose exec api python scripts/run_demo.py --running
docker compose exec api python -m maw.api.keys --workspace demo --role approver --label me   # prints a key
```

Open <http://localhost:8601> and enter the key. These agents follow the same script whatever the goal is.

### Docker, with real models

```bash
cp .env.example .env     # set ANTHROPIC_API_KEY, or OPENAI_API_KEY and the three MAW_*_MODEL values
docker compose up --build -d
docker compose exec api python -m maw.api.keys --workspace demo --role approver --label me
```

Real models cost money. Each run is limited to 100,000 tokens by default (`MAW_LIMITS__MAX_TOKENS`).

| Service | Address |
|---|---|
| UI | <http://localhost:8601> |
| API, with docs at `/docs` | <http://localhost:8100> |
| Postgres / Redis | `localhost:5433` / `localhost:6380` |

All ports are published on localhost only. Chroma has no login, so it is not published at all.

### API

```bash
curl -s localhost:8100/v1/workflows -H "Authorization: Bearer $KEY" -H "Idempotency-Key: $(uuidgen)" \
  -H "Content-Type: application/json" -d '{"goal": "Compare two hosting plans", "limits": {"max_tokens": 50000}}'
curl -N localhost:8100/v1/workflows/$RUN/events -H "Authorization: Bearer $KEY"          # live events
curl -s localhost:8100/v1/approvals -H "Authorization: Bearer $KEY"                      # what is waiting
curl -s -X POST localhost:8100/v1/approvals/$APPROVAL/approve -H "Authorization: Bearer $KEY"
```

## Design decisions

| Problem | Decision |
|---|---|
| **A worker dies in the middle of a run** | Every step is checkpointed in Postgres. A worker owns a run through a lease with a counter, and its writes check that counter, so a worker that lost its lease cannot overwrite the new owner. A sweeper finds abandoned runs. |
| **Queue messages get lost or arrive twice** | A message holds only IDs and is treated as a hint. Workers decide what to do from the database, so a duplicate does nothing and a lost one is found again. |
| **A crash during a risky tool call** | Tool calls are recorded before they run. If the outcome is unknown, a person is asked what happened. The call is never repeated automatically. |
| **The model must not talk its way past approval** | A tool's risk is fixed in code and never shown to the model. An approval covers the exact arguments, by hash, and a database constraint rejects a risky call without one. |
| **Waiting hours for a person** | A paused run holds no worker, connection, or lease. It resumes from its checkpoint on any worker. |
| **Agents that loop or overspend** | Steps, revisions, tool calls, tokens, and active time have limits, counted in the checkpoint so that a restart does not reset them. |
| **The reviewer is a model too** | It only fills in a verdict for each criterion and a confidence. Code decides whether to accept, revise, or ask a person. |
| **Live updates without gaps** | Events go to Postgres first, then Redis. A stream subscribes, replays what the client missed, and removes duplicates. Without Redis it falls back to Postgres. |
| **Prompt injection** | Tool output and memories are marked as untrusted data. HTTP tools refuse private addresses, file tools stay inside the workspace, and the UI never loads images from results. |
| **Memory should help, never break a run** | Postgres holds the memories and Chroma is an index that can be rebuilt. If Chroma is down, runs continue without memories. |

Details are in [docs/DESIGN.md](docs/DESIGN.md), and the rules for changing the code are in [CLAUDE.md](CLAUDE.md).

## Use it with llm-gateway

`llm-gateway` is a separate OpenAI-compatible gateway with budgets, rate limits, and failover between providers. To
send model calls through it, set these in `.env`:

```bash
OPENAI_BASE_URL=http://localhost:8000/v1                   # from Docker: http://host.docker.internal:8000/v1
OPENAI_API_KEY=sk-gw-...                                   # a gateway key, not an OpenAI key
MAW_PLANNER_MODEL=openai:claude-sonnet                     # openai: plus an alias from the gateway's routing.yaml
MAW_WORKER_MODEL=openai:claude-sonnet
MAW_REVIEWER_MODEL=openai:claude-sonnet
```

- The prefix is always `openai:`, because that is the API the gateway speaks. The alias can still lead to Claude.
- `anthropic:` models do not go through the gateway. Structured answers are tool calls, so any fallback model must
  support tools.
- Newer Claude models (Opus and Sonnet from 5.5) refuse a forced tool choice. For an alias with `claude` in its name,
  this project asks for the tool in the prompt instead. An alias like `gpt-4o` forces it, so do not let one fall back
  to those models.
- The gateway reserves budget for the largest possible answer, 16,000 tokens per call. Lower
  `MAW_LLM_MAX_OUTPUT_TOKENS` if a small budget rejects calls.
- Embeddings run locally and do not use the gateway.

## Use it with Gemini

Gemini has an OpenAI-compatible API, so it uses the same adapter:

```bash
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_API_KEY=...                                         # a Gemini key
MAW_PLANNER_MODEL=openai:gemini-3.6-flash
MAW_WORKER_MODEL=openai:gemini-3.6-flash
MAW_REVIEWER_MODEL=openai:gemini-3.6-flash
```

The free tier can be slow or overloaded, and Google may use what you send on it to improve its products.

## Development

```bash
make lint                # ruff and strict mypy
make test-unit           # offline: no Docker, network, or API keys
make test-pg             # integration tests on temporary Postgres, Redis, and Chroma
```

To run the services without Docker, start Postgres and Redis, then `make migrate`, and `make chroma`, `make api`,
`make worker`, `make beat`, and `make ui`, each in its own terminal.

The integration tests use real servers and a real Celery worker. They kill workers in the middle of model and tool
calls and check that every run recovers and that no side effect happens twice. [CI](.github/workflows/ci.yml) runs
linting, both test suites, and the demo inside Docker.

```
src/maw/
  graph/     nodes, routing, and limits (LangGraph)
  llm/       Claude and OpenAI adapters, token budget, prompts
  tools/     tool contract, executor, SSRF guard, built-in tools
  runtime/   runner, leases, events, approvals
  worker/    Celery tasks and the sweeper
  api/       routes, auth, live events
  memory/    checkpoints, embeddings, Chroma
  ui/        Streamlit app, a client of the API
  demo/      scripted agents
```

## Docker verification checklist

CI builds the image on Linux, starts every service, checks that the app does not run as root, runs the demo inside the
containers, and checks that its memory reached Chroma. It does not click through the UI or test an outage. To check an
installation yourself:

- [ ] `docker compose config --quiet` prints nothing.
- [ ] `WORKER_APP=maw.demo.worker docker compose up --build -d` builds and starts everything.
- [ ] `docker compose ps -a`: `migrate` exited with 0; `postgres`, `redis`, `api`, and `ui` are healthy; `worker`, `beat`,
      and `chroma` are running.
- [ ] `docker compose exec api id -u` prints `10001`, so the app does not run as root.
- [ ] `curl -s localhost:8100/readyz` says `"status":"ok"`.
- [ ] `docker compose exec api python scripts/run_demo.py --running` ends with a result. Run it twice: the second run
      prints `[memory]   recalled from earlier runs`.
- [ ] The UI at <http://localhost:8601> accepts a new API key and shows the demo runs after you create it in the
      `demo` workspace.
- [ ] `docker compose stop chroma`, then the demo again: it still succeeds. Start it again with `docker compose start chroma`.
- [ ] `docker compose down` keeps the data. `docker compose down --volumes` deletes it.

## Known limits

- Real models have had little testing: one simple goal on `gemini-3.6-flash`, which planned, calculated, asked for
  approval, and passed review. Claude and OpenAI models have not been called yet. Tests use scripted agents, so expect
  to tune the prompts.
- Approvers can approve runs they submitted themselves.
- Keys are revoked with SQL (`api_keys.revoked_at`), and there is no rate limiting per key yet.
- Saved memories cannot be listed or deleted through the API or UI.
- The UI asks for the API key again after a page reload, and it sets only the goal, not the limits.
- Tasks in a run are executed one after another.
- Local embeddings read the first 256 tokens of a goal, and the similarity threshold (0.2) comes from a small sample.
- The Compose file is for one machine. For a server, use real passwords, TLS, and managed databases.
