#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

POLICY_BACKEND="${POLICY_BACKEND:-openpi_checkpoint}"
POLICY_NAME="${POLICY_NAME:-pi05_libero}"
PORT="${PORT:-8000}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/outputs/$(date -u +%Y%m%d-%H%M%S)_policy_server_${POLICY_NAME}}"
SERVER_LOG="${SERVER_LOG:-$RUN_DIR/server.log}"

OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$REPO_ROOT/.cache/openpi}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
POLICY_CONFIG="${POLICY_CONFIG:-pi05_libero}"
POLICY_DIR="${POLICY_DIR:-gs://openpi-assets/checkpoints/pi05_libero}"

POLICY_SERVER_CMD="${POLICY_SERVER_CMD:-}"
POLICY_SERVER_CWD="${POLICY_SERVER_CWD:-$REPO_ROOT}"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$SERVER_LOG") 2>&1

echo "Policy backend: $POLICY_BACKEND"
echo "Policy name: $POLICY_NAME"
echo "Port: $PORT"
echo "Server log: $SERVER_LOG"

case "$POLICY_BACKEND" in
  openpi|openpi_checkpoint)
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

    mkdir -p "$OPENPI_DATA_HOME"
    echo "OpenPI dir: $OPENPI_DIR"
    echo "OPENPI_DATA_HOME: $OPENPI_DATA_HOME"
    echo "Policy config: $POLICY_CONFIG"
    echo "Policy dir: $POLICY_DIR"

    export OPENPI_DATA_HOME
    export UV_CACHE_DIR

    cd "$OPENPI_DIR"
    exec uv run --no-sync scripts/serve_policy.py \
      --port="$PORT" \
      policy:checkpoint \
      --policy.config="$POLICY_CONFIG" \
      --policy.dir="$POLICY_DIR" \
      "$@"
    ;;

  command|custom_command)
    if [[ -z "$POLICY_SERVER_CMD" ]]; then
      echo "POLICY_SERVER_CMD is required when POLICY_BACKEND=$POLICY_BACKEND." >&2
      exit 2
    fi

    echo "Policy server cwd: $POLICY_SERVER_CWD"
    echo "Policy server command: $POLICY_SERVER_CMD"
    export PORT POLICY_NAME RUN_DIR
    cd "$POLICY_SERVER_CWD"
    exec bash -lc "$POLICY_SERVER_CMD"
    ;;

  external|none)
    echo "POLICY_BACKEND=$POLICY_BACKEND does not start a local server." >&2
    echo "Start your policy server separately, then run the LIBERO client against HOST:PORT." >&2
    exit 0
    ;;

  *)
    echo "Unsupported POLICY_BACKEND: $POLICY_BACKEND" >&2
    echo "Supported: openpi_checkpoint, command, external" >&2
    exit 2
    ;;
esac
