.DEFAULT_GOAL := help
UV ?= uv
PG_BIN ?= $(shell brew --prefix postgresql@15 2>/dev/null)/bin
CHECK_DIRS := src tests migrations scripts

.PHONY: help install lint fmt test-unit test-integration test-pg test migrate migrate-sql api api-key worker beat chroma embeddings reindex ui demo revision

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:  ## Create .venv and install all deps (incl. dev)
	$(UV) sync

lint:  ## Ruff + strict mypy
	$(UV) run ruff check $(CHECK_DIRS)
	$(UV) run ruff format --check $(CHECK_DIRS)
	$(UV) run mypy

fmt:  ## Auto-format
	$(UV) run ruff check --fix $(CHECK_DIRS)
	$(UV) run ruff format $(CHECK_DIRS)

test-unit:  ## Offline unit tests (no Docker, network, or API keys)
	$(UV) run pytest -m "not integration"

test-integration:  ## Tests needing real services (set TEST_DATABASE_URL and TEST_REDIS_URL to throwaways)
	$(UV) run pytest -m integration

test-pg:  ## Integration tests on temporary Homebrew Postgres and Redis, and Chroma (ARGS=path narrows it)
	PG_BIN="$(PG_BIN)" ./scripts/with_temp_services.sh $(UV) run pytest -m integration $(ARGS)

test:  ## Everything (integration tests skip without TEST_DATABASE_URL)
	$(UV) run pytest

migrate:  ## Apply DB migrations (MAW_DATABASE_URL)
	$(UV) run alembic upgrade head
	$(UV) run python -m maw.memory.checkpointer

migrate-sql:  ## Render migration SQL without a DB
	$(UV) run alembic upgrade head --sql

api:  ## Run the HTTP API on MAW_API_PORT
	$(UV) run python -m maw.api.main

api-key:  ## Create an API key: make api-key workspace=demo role=approver label=me
	$(UV) run python -m maw.api.keys --workspace "$(workspace)" --role "$(role)" --label "$(label)"

worker:  ## Run a Celery worker
	$(UV) run celery -A maw.worker.celery_app worker --loglevel INFO

beat:  ## Run the Celery scheduler (starts the sweeper every 30s; run exactly one)
	mkdir -p .data
	$(UV) run celery -A maw.worker.celery_app beat --loglevel INFO --schedule .data/celerybeat-schedule

chroma:  ## Run a local Chroma server (memory is optional: runs work without it)
	mkdir -p .data/chroma
	.venv/bin/chroma run --host 127.0.0.1 --port 8200 --path .data/chroma

embeddings:  ## Download the MiniLM model ahead of time (about 80 MB)
	$(UV) run python -m maw.memory.embeddings

reindex:  ## Rebuild the Chroma index from Postgres
	$(UV) run python -m maw.memory.reindex

ui:  ## Run the Streamlit UI on port 8601 (needs the API)
	$(UV) run streamlit run src/maw/ui/app.py

demo:  ## Scripted workflow end to end on temporary servers, no API keys (ARGS=--ask to decide yourself)
	@PG_BIN="$(PG_BIN)" ./scripts/with_temp_services.sh sh -c '\
	  export MAW_DATABASE_URL="$$TEST_DATABASE_URL" MAW_REDIS_URL="$$TEST_REDIS_URL" MAW_CHROMA_URL="$$TEST_CHROMA_URL"; \
	  $(MAKE) -s migrate && $(UV) run python scripts/run_demo.py $(ARGS)'

revision:  ## New migration: make revision m="message"
	$(UV) run alembic revision -m "$(m)"
