#!/usr/bin/env python3
"""Create one LIBERO env with OSMesa and verify image observations."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np


REQUIRED_OBS_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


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
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MPLCONFIGDIR", str(repo_root / ".cache" / "matplotlib"))
    os.environ.setdefault("MESA_SHADER_CACHE_DIR", str(repo_root / ".cache" / "mesa_shader_cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MESA_SHADER_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    ensure_libero_config()

    try:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except Exception as exc:  # pragma: no cover - depends on target env
        print(f"Failed to import LIBERO render dependencies: {exc}", file=sys.stderr)
        print("Run from external/openpi after activating examples/libero/.venv.", file=sys.stderr)
        return 1

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.suite not in benchmark_dict:
        print(f"Unknown LIBERO suite: {args.suite}", file=sys.stderr)
        return 2

    task_suite = benchmark_dict[args.suite]()
    task = task_suite.get_task(args.task_id)
    init_states = task_suite.get_task_init_states(args.task_id)
    if args.init_state_id >= len(init_states):
        print(
            f"init-state-id {args.init_state_id} is out of range; "
            f"{len(init_states)} states available.",
            file=sys.stderr,
        )
        return 2

    bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(bddl_file),
        "camera_heights": args.resolution,
        "camera_widths": args.resolution,
    }

    env = OffScreenRenderEnv(**env_args)
    try:
        env.seed(args.seed)
        env.reset()
        obs = env.set_init_state(init_states[args.init_state_id])

        missing = [key for key in REQUIRED_OBS_KEYS if key not in obs]
        if missing:
            print(f"Missing observation keys: {missing}", file=sys.stderr)
            return 3

        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            image = obs[key]
            print(f"{key}: shape={getattr(image, 'shape', None)} dtype={getattr(image, 'dtype', None)}")
            if getattr(image, "ndim", 0) != 3 or image.shape[-1] != 3:
                print(f"{key} is not an RGB image.", file=sys.stderr)
                return 3

        action_dim = int(getattr(env, "action_dim", 7))
        action = np.zeros(action_dim, dtype=np.float32)
        for step_idx in range(args.steps):
            obs, reward, done, info = env.step(action)
            print(f"dummy_step={step_idx + 1} reward={reward} done={done}")

        print("MUJOCO_GL:", os.environ["MUJOCO_GL"])
        print("Render check passed.")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
