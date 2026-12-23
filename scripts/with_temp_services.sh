#!/usr/bin/env bash
# Run a command with TEST_DATABASE_URL and TEST_REDIS_URL pointing at temporary servers, removed on exit.
# Postgres listens only on a Unix socket and Redis on a free local port, so neither clashes with a running one.
set -euo pipefail

: "${PG_BIN:?set PG_BIN to the directory containing initdb and pg_ctl}"
dir="$(mktemp -d /tmp/maw-test.XXXXXX)"  # short path: Unix socket paths are limited to ~100 characters
redis_pid=""

cleanup() {
  [ -z "$redis_pid" ] || kill "$redis_pid" 2>/dev/null || true
  "$PG_BIN/pg_ctl" -D "$dir/data" -m immediate stop >/dev/null 2>&1 || true
  rm -rf "$dir"
}
trap cleanup EXIT

port="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
redis-server --bind 127.0.0.1 --port "$port" --dir "$dir" --save "" >"$dir/redis.log" 2>&1 &
redis_pid=$!

"$PG_BIN/initdb" -D "$dir/data" -U maw -A trust -E UTF8 --no-locale >/dev/null
if ! "$PG_BIN/pg_ctl" -D "$dir/data" -l "$dir/log" -w -o "-c listen_addresses='' -k $dir" start >/dev/null; then
  cat "$dir/log" >&2
  exit 1
fi
if ! kill -0 "$redis_pid" 2>/dev/null; then
  cat "$dir/redis.log" >&2
  exit 1
fi

export TEST_DATABASE_URL="postgresql+psycopg://maw@/postgres?host=$dir"
export TEST_REDIS_URL="redis://127.0.0.1:$port/0"
"$@"
