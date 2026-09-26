#!/usr/bin/env bash
set -Eeuo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$repo/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$repo/.env.local"
  set +a
fi
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
python_executable="${JWP_PYTHON:-python}"
exec "$python_executable" -m jwp.cli "$@"
