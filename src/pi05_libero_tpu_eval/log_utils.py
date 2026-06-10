"""Small logging and run-directory helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .config import EvalConfig


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def default_run_name(config: EvalConfig) -> str:
    return f"{utc_timestamp()}_{config.libero.task_suite_name}_{config.policy.name}"


def ensure_run_dir(config: EvalConfig) -> Path:
    run_dir = config.configured_run_dir_path
    if run_dir is None:
        run_dir = config.output_root_path / default_run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    if config.outputs.save_videos:
        (run_dir / "videos").mkdir(parents=True, exist_ok=True)
    return run_dir
