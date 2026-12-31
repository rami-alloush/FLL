#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$REPO_ROOT/sim"

args=()
for arg in "$@"; do
  if [[ "$arg" != -* && -e "$arg" ]]; then
    args+=("$(realpath "$arg")")
  else
    args+=("$arg")
  fi
done

cd "$SIM_DIR"
exec uv run fll-sim launch "${args[@]}"
