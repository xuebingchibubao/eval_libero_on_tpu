#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="${1:-${RUN_DIR:-}}"
OPENPI_DIR="${OPENPI_DIR:-$REPO_ROOT/external/openpi}"

if [[ -z "$RUN_DIR" ]]; then
  echo "Usage: $0 RUN_DIR" >&2
  exit 1
fi

mkdir -p "$RUN_DIR"
env | sort > "$RUN_DIR/env.txt"

{
  echo "wrapper_repo:"
  if git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$REPO_ROOT" rev-parse HEAD
    git -C "$REPO_ROOT" status --short
  else
    echo "not a git repository"
  fi

  echo
  echo "openpi:"
  if [[ -d "$OPENPI_DIR/.git" ]]; then
    git -C "$OPENPI_DIR" rev-parse HEAD
    git -C "$OPENPI_DIR" status --short
  else
    echo "OpenPI checkout not found at $OPENPI_DIR"
  fi
} > "$RUN_DIR/git_revisions.txt"

echo "Collected env.txt and git_revisions.txt in $RUN_DIR"
