#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
experiment="${1:-llama2_7b_main}"
shift || true
run_dir="${JWP_OUTPUT_ROOT:-$repo/outputs}/launches/$experiment"
mkdir -p "$run_dir"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log="$run_dir/$stamp.log"
pid_file="$run_dir/$stamp.pid"
nohup "$repo/run.sh" reproduce --experiment "$experiment" "$@" >"$log" 2>&1 &
pid=$!
printf '%s\n' "$pid" >"$pid_file"
printf 'PID=%s\nLOG=%s\n' "$pid" "$log"
