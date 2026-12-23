#!/usr/bin/env bash
# Run a command with TEST_DATABASE_URL, TEST_REDIS_URL, and TEST_CHROMA_URL pointing at temporary servers,
# removed on exit. Postgres listens only on a Unix socket, and Redis and Chroma on free local ports, so none of
# them clashes with a running one.
set -euo pipefail

: "${PG_BIN:?set PG_BIN to the directory containing initdb and pg_ctl}"
dir="$(mktemp -d /tmp/maw-test.XXXXXX)"  # short path: Unix socket paths are limited to ~100 characters
redis_pid=""
chroma_pid=""

cleanup() {
  [ -z "$redis_pid" ] || kill "$redis_pid" 2>/dev/null || true
  [ -z "$chroma_pid" ] || kill "$chroma_pid" 2>/dev/null || true
  "$PG_BIN/pg_ctl" -D "$dir/data" -m immediate stop >/dev/null 2>&1 || true
  rm -rf "$dir"
}
trap cleanup EXIT

free_port() {
  python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}

port="$(free_port)"
redis-server --bind 127.0.0.1 --port "$port" --dir "$dir" --save "" >"$dir/redis.log" 2>&1 &
redis_pid=$!

# Tests that need Chroma wait until it is ready, so the others do not have to.
chroma_port="$(free_port)"
"$(dirname "$0")/../.venv/bin/chroma" run --host 127.0.0.1 --port "$chroma_port" --path "$dir/chroma" \
  >"$dir/chroma.log" 2>&1 &
chroma_pid=$!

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
export TEST_CHROMA_URL="http://127.0.0.1:$chroma_port"
"$@"
