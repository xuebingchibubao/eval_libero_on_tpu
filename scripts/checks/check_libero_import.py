#!/usr/bin/env python3
"""Validate LIBERO imports and suite metadata in the client environment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def ensure_libero_config() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    openpi_dir = Path(os.environ.get("OPENPI_DIR", repo_root / "external" / "openpi")).expanduser().resolve()
    benchmark_root = openpi_dir / "third_party" / "libero" / "libero" / "libero"
    config_dir = Path(os.environ.setdefault("LIBERO_CONFIG_PATH", str(repo_root / ".cache" / "libero")))
    config_file = config_dir / "config.yaml"
    if config_file.exists() or not benchmark_root.exists():
        return

    config_dir.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        "\n".join(
            [
                f"benchmark_root: {benchmark_root}",
                f"bddl_files: {benchmark_root / 'bddl_files'}",
                f"init_states: {benchmark_root / 'init_files'}",
                f"datasets: {benchmark_root.parent / 'datasets'}",
                f"assets: {benchmark_root / 'assets'}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MPLCONFIGDIR", str(repo_root / ".cache" / "matplotlib"))
    os.environ.setdefault("MESA_SHADER_CACHE_DIR", str(repo_root / ".cache" / "mesa_shader_cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MESA_SHADER_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    ensure_libero_config()

    try:
        import libero  # noqa: F401
        from libero.libero import benchmark
    except Exception as exc:  # pragma: no cover - depends on target env
        print(f"Failed to import LIBERO: {exc}", file=sys.stderr)
        print("Run from external/openpi after activating examples/libero/.venv.", file=sys.stderr)
        return 1

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.suite not in benchmark_dict:
        print(f"Unknown LIBERO suite: {args.suite}", file=sys.stderr)
        print("Available suites:", sorted(benchmark_dict), file=sys.stderr)
        return 2

    task_suite = benchmark_dict[args.suite]()
    if args.task_id >= task_suite.n_tasks:
        print(
            f"task-id {args.task_id} is out of range for {args.suite} "
            f"with {task_suite.n_tasks} tasks.",
            file=sys.stderr,
        )
        return 2

    task = task_suite.get_task(args.task_id)
    print("MUJOCO_GL:", os.environ["MUJOCO_GL"])
    print("suite:", args.suite)
    print("num_tasks:", task_suite.n_tasks)
    print("task_id:", args.task_id)
    print("task_name:", getattr(task, "name", "unknown"))
    print("task_language:", getattr(task, "language", "unknown"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
