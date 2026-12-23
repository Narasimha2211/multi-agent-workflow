#!/usr/bin/env bash
# Run a command with TEST_DATABASE_URL pointing at a temporary Postgres, removed on exit.
# It listens only on a Unix socket in a private directory, so it cannot clash with a running server.
set -euo pipefail

: "${PG_BIN:?set PG_BIN to the directory containing initdb and pg_ctl}"
dir="$(mktemp -d /tmp/maw-pg.XXXXXX)"  # short path: Unix socket paths are limited to ~100 characters

cleanup() {
  "$PG_BIN/pg_ctl" -D "$dir/data" -m immediate stop >/dev/null 2>&1 || true
  rm -rf "$dir"
}
trap cleanup EXIT

"$PG_BIN/initdb" -D "$dir/data" -U maw -A trust -E UTF8 --no-locale >/dev/null
if ! "$PG_BIN/pg_ctl" -D "$dir/data" -l "$dir/log" -w -o "-c listen_addresses='' -k $dir" start >/dev/null; then
  cat "$dir/log" >&2
  exit 1
fi

TEST_DATABASE_URL="postgresql+psycopg://maw@/postgres?host=$dir" "$@"
