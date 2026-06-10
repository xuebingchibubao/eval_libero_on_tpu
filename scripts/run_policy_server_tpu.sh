#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$REPO_ROOT/.cache/openpi}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
PORT="${PORT:-8000}"
POLICY_CONFIG="${POLICY_CONFIG:-pi05_libero}"
POLICY_DIR="${POLICY_DIR:-gs://openpi-assets/checkpoints/pi05_libero}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/outputs/$(date -u +%Y%m%d-%H%M%S)_policy_server_${POLICY_CONFIG}}"
SERVER_LOG="${SERVER_LOG:-$RUN_DIR/server.log}"

if [[ ! -d "$OPENPI_DIR" ]]; then
  echo "OpenPI checkout not found at $OPENPI_DIR" >&2
  echo "Clone OpenPI into external/openpi or set OPENPI_DIR." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed or is not on PATH." >&2
  echo "Run scripts/setup/setup_openpi_server_env.sh, or install uv and rerun." >&2
  exit 127
fi

mkdir -p "$OPENPI_DATA_HOME" "$RUN_DIR"
exec > >(tee -a "$SERVER_LOG") 2>&1

echo "OpenPI dir: $OPENPI_DIR"
echo "OPENPI_DATA_HOME: $OPENPI_DATA_HOME"
echo "Policy config: $POLICY_CONFIG"
echo "Policy dir: $POLICY_DIR"
echo "Port: $PORT"
echo "Server log: $SERVER_LOG"

export OPENPI_DATA_HOME
export UV_CACHE_DIR

cd "$OPENPI_DIR"
exec uv run --no-sync scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config="$POLICY_CONFIG" \
  --policy.dir="$POLICY_DIR" \
  "$@"
