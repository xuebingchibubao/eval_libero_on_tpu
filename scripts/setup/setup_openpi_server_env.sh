#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"
OPENPI_REPO="${OPENPI_REPO:-https://github.com/Physical-Intelligence/openpi.git}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
JAX_TPU_SPEC="${JAX_TPU_SPEC:-jax[tpu]==0.5.3}"
export UV_CACHE_DIR

if [[ ! -d "$OPENPI_DIR/.git" ]]; then
  if [[ "${CLONE_OPENPI:-0}" == "1" ]]; then
    mkdir -p "$(dirname "$OPENPI_DIR")"
    git clone --recurse-submodules "$OPENPI_REPO" "$OPENPI_DIR"
  else
    cat >&2 <<EOF
OpenPI checkout not found at:
  $OPENPI_DIR

Create it with:
  mkdir -p "$REPO_ROOT/external"
  git clone --recurse-submodules "$OPENPI_REPO" "$OPENPI_DIR"

Or rerun with CLONE_OPENPI=1.
EOF
    exit 1
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing uv for the current user."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

cd "$OPENPI_DIR"
git submodule update --init --recursive

export GIT_LFS_SKIP_SMUDGE="${GIT_LFS_SKIP_SMUDGE:-1}"
uv sync
uv pip install -e .

uv pip install -U "$JAX_TPU_SPEC" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$REPO_ROOT/.cache/openpi}"
mkdir -p "$OPENPI_DATA_HOME"

echo "OpenPI server environment is ready."
echo "Validate TPU JAX with:"
echo "  cd \"$OPENPI_DIR\" && uv run --no-sync python \"$REPO_ROOT/scripts/checks/check_jax_tpu.py\""
