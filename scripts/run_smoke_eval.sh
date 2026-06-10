#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SUITE="${SUITE:-libero_spatial}"
NUM_TRIALS="${NUM_TRIALS:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
POLICY_NAME="${POLICY_NAME:-pi05_libero}"
POLICY_BACKEND="${POLICY_BACKEND:-openpi_checkpoint}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/outputs/$(date -u +%Y%m%d-%H%M%S)_${SUITE}_${POLICY_NAME}}"
SERVER_READY_TIMEOUT_SECONDS="${SERVER_READY_TIMEOUT_SECONDS:-900}"
SUMMARY_JSON="$RUN_DIR/summary.json"
UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
START_POLICY_SERVER="${START_POLICY_SERVER:-1}"
if [[ "$POLICY_BACKEND" == "external" || "$POLICY_BACKEND" == "none" ]]; then
  START_POLICY_SERVER=0
fi

mkdir -p "$RUN_DIR"
export RUN_DIR HOST PORT POLICY_NAME POLICY_BACKEND UV_CACHE_DIR

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "Run dir: $RUN_DIR"
if [[ "$START_POLICY_SERVER" == "1" ]]; then
  echo "Starting policy server..."
  "$REPO_ROOT/scripts/run_policy_server.sh" &
  SERVER_PID="$!"
else
  echo "Using external policy server at $HOST:$PORT"
  SERVER_PID=""
fi

echo "Waiting for policy server at $HOST:$PORT ..."
READY=0
DEADLINE=$((SECONDS + SERVER_READY_TIMEOUT_SECONDS))
while (( SECONDS < DEADLINE )); do
  if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    SERVER_EXIT_CODE=0
    wait "$SERVER_PID" || SERVER_EXIT_CODE="$?"
    echo "Policy server exited before becoming ready with code $SERVER_EXIT_CODE." >&2
    exit "$SERVER_EXIT_CODE"
  fi

  if python - "$HOST" "$PORT" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])

try:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        sock.connect((host, port))
except OSError:
    raise SystemExit(1)
PY
  then
    READY=1
    break
  fi
  sleep 2
done

if [[ "$READY" != "1" ]]; then
  echo "Timed out waiting for $HOST:$PORT after ${SERVER_READY_TIMEOUT_SECONDS}s." >&2
  exit 1
fi

echo "Server is accepting TCP connections on $HOST:$PORT"

CLIENT_EXIT_CODE=0
"$REPO_ROOT/scripts/run_libero_client_cpu.sh" "$SUITE" "$NUM_TRIALS" "$HOST" "$PORT" || CLIENT_EXIT_CODE="$?"

read -r SUCCESS_RATE TOTAL_EPISODES NUM_SUCCESSES < <(python - "$RUN_DIR/client.log" <<'PY'
import pathlib
import re
import sys

log_path = pathlib.Path(sys.argv[1])
text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""

rate_match = re.search(r"Total success rate:\s*([0-9.]+)", text)
episodes_match = re.search(r"Total episodes:\s*(\d+)", text)
successes = re.findall(r"# successes:\s*(\d+)", text)

rate = rate_match.group(1) if rate_match else "null"
episodes = episodes_match.group(1) if episodes_match else "null"
num_successes = successes[-1] if successes else "null"
print(rate, episodes, num_successes)
PY
)

SERVER_PID_JSON="null"
if [[ -n "$SERVER_PID" ]]; then
  SERVER_PID_JSON="$SERVER_PID"
fi

cat > "$SUMMARY_JSON" <<EOF
{
  "suite": "$SUITE",
  "policy": "$POLICY_NAME",
  "policy_backend": "$POLICY_BACKEND",
  "checkpoint": "${POLICY_DIR:-gs://openpi-assets/checkpoints/pi05_libero}",
  "num_trials_per_task": $NUM_TRIALS,
  "num_episodes": $TOTAL_EPISODES,
  "num_successes": $NUM_SUCCESSES,
  "success_rate": $SUCCESS_RATE,
  "mujoco_gl": "${MUJOCO_GL:-osmesa}",
  "tpu_type": "v6e",
  "server_pid": $SERVER_PID_JSON,
  "client_exit_code": $CLIENT_EXIT_CODE,
  "run_dir": "$RUN_DIR",
  "server_log": "$RUN_DIR/server.log",
  "client_log": "$RUN_DIR/client.log",
  "video_dir": "$RUN_DIR/videos"
}
EOF

"$REPO_ROOT/scripts/collect_run_artifacts.sh" "$RUN_DIR" || true
echo "Summary written to $SUMMARY_JSON"
exit "$CLIENT_EXIT_CODE"
