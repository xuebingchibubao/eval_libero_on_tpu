#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SUITE="${1:-libero_spatial}"
NUM_TRIALS="${2:-1}"
HOST="${3:-${HOST:-127.0.0.1}}"
PORT="${4:-${PORT:-8000}}"

OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"
MUJOCO_GL="${MUJOCO_GL:-osmesa}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$REPO_ROOT/.cache/libero}"
MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_ROOT/.cache/matplotlib}"
MESA_SHADER_CACHE_DIR="${MESA_SHADER_CACHE_DIR:-$REPO_ROOT/.cache/mesa_shader_cache}"
POLICY_NAME="${POLICY_NAME:-pi05_libero}"
POLICY_REPLAN_STEPS="${POLICY_REPLAN_STEPS:-5}"
LIBERO_RESIZE_SIZE="${LIBERO_RESIZE_SIZE:-224}"
LIBERO_NUM_STEPS_WAIT="${LIBERO_NUM_STEPS_WAIT:-10}"
LIBERO_SEED="${LIBERO_SEED:-7}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/outputs/$(date -u +%Y%m%d-%H%M%S)_${SUITE}_${POLICY_NAME}}"
CLIENT_LOG="${CLIENT_LOG:-$RUN_DIR/client.log}"
VIDEO_OUT_PATH="${VIDEO_OUT_PATH:-$RUN_DIR/videos}"

if [[ ! -d "$OPENPI_DIR" ]]; then
  echo "OpenPI checkout not found at $OPENPI_DIR" >&2
  echo "Clone OpenPI into external/openpi or set OPENPI_DIR." >&2
  exit 1
fi

if [[ ! -f "$OPENPI_DIR/examples/libero/.venv/bin/activate" ]]; then
  echo "LIBERO client venv not found at $OPENPI_DIR/examples/libero/.venv" >&2
  echo "Run scripts/setup/setup_libero_client_env.sh first." >&2
  exit 1
fi

mkdir -p "$RUN_DIR" "$VIDEO_OUT_PATH" "$MPLCONFIGDIR" "$MESA_SHADER_CACHE_DIR"
mkdir -p "$LIBERO_CONFIG_PATH"

LIBERO_BENCHMARK_ROOT="$OPENPI_DIR/third_party/libero/libero/libero"
LIBERO_CONFIG_FILE="$LIBERO_CONFIG_PATH/config.yaml"
if [[ ! -f "$LIBERO_CONFIG_FILE" && -d "$LIBERO_BENCHMARK_ROOT" ]]; then
  cat > "$LIBERO_CONFIG_FILE" <<EOF
benchmark_root: $LIBERO_BENCHMARK_ROOT
bddl_files: $LIBERO_BENCHMARK_ROOT/bddl_files
init_states: $LIBERO_BENCHMARK_ROOT/init_files
datasets: $OPENPI_DIR/third_party/libero/libero/datasets
assets: $LIBERO_BENCHMARK_ROOT/assets
EOF
fi

exec > >(tee -a "$CLIENT_LOG") 2>&1

echo "OpenPI dir: $OPENPI_DIR"
echo "Suite: $SUITE"
echo "Trials per task: $NUM_TRIALS"
echo "Policy server: $HOST:$PORT"
echo "MUJOCO_GL: $MUJOCO_GL"
echo "Video output: $VIDEO_OUT_PATH"
echo "Client log: $CLIENT_LOG"

cd "$OPENPI_DIR"
source examples/libero/.venv/bin/activate
export PYTHONPATH="${PYTHONPATH:-}:$OPENPI_DIR/third_party/libero"
export MUJOCO_GL
export LIBERO_CONFIG_PATH
export MPLCONFIGDIR
export MESA_SHADER_CACHE_DIR

python examples/libero/main.py \
  --args.host "$HOST" \
  --args.port "$PORT" \
  --args.task-suite-name "$SUITE" \
  --args.num-trials-per-task "$NUM_TRIALS" \
  --args.video-out-path "$VIDEO_OUT_PATH" \
  --args.replan-steps "$POLICY_REPLAN_STEPS" \
  --args.resize-size "$LIBERO_RESIZE_SIZE" \
  --args.num-steps-wait "$LIBERO_NUM_STEPS_WAIT" \
  --args.seed "$LIBERO_SEED" \
  "${@:5}"
