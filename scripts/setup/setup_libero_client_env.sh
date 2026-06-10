#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"
PYTHON_VERSION="${PYTHON_VERSION:-3.8}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
export UV_CACHE_DIR

if [[ ! -d "$OPENPI_DIR" ]]; then
  echo "OpenPI checkout not found at $OPENPI_DIR" >&2
  echo "Clone OpenPI into external/openpi before creating the LIBERO client env." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing uv for the current user."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

cd "$OPENPI_DIR"
uv venv --python "$PYTHON_VERSION" examples/libero/.venv
source examples/libero/.venv/bin/activate

uv pip sync \
  examples/libero/requirements.txt \
  third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match

uv pip install -e packages/openpi-client
uv pip install -e third_party/libero

echo "LIBERO client environment is ready."
echo "Use it with:"
echo "  cd \"$OPENPI_DIR\""
echo "  source examples/libero/.venv/bin/activate"
echo "  export PYTHONPATH=\"\$PYTHONPATH:$OPENPI_DIR/third_party/libero\""
echo "  export MUJOCO_GL=osmesa"
