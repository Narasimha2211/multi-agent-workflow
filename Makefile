.DEFAULT_GOAL := help
UV ?= uv
PG_BIN ?= $(shell brew --prefix postgresql@15 2>/dev/null)/bin
CHECK_DIRS := src tests migrations

.PHONY: help install lint fmt test-unit test-integration test-pg test migrate migrate-sql revision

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

test-integration:  ## Tests needing real services (set TEST_DATABASE_URL to a throwaway DB)
	$(UV) run pytest -m integration

test-pg:  ## Integration tests against a temporary Homebrew Postgres
	PG_BIN="$(PG_BIN)" ./scripts/with_temp_postgres.sh $(UV) run pytest -m integration

test:  ## Everything (integration tests skip without TEST_DATABASE_URL)
	$(UV) run pytest

migrate:  ## Apply DB migrations (MAW_DATABASE_URL)
	$(UV) run alembic upgrade head

migrate-sql:  ## Render migration SQL without a DB
	$(UV) run alembic upgrade head --sql

revision:  ## New migration: make revision m="message"
	$(UV) run alembic revision -m "$(m)"
