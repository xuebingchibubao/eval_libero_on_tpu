"""Launch a policy server and LIBERO client from a YAML config."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Dict, List, Optional

from .config import dump_yaml, load_eval_config
from .log_utils import ensure_run_dir
from .paths import REPO_ROOT, repo_path


def render_template(value: str, config, run_dir: Path) -> str:
    return value.format(
        repo_root=REPO_ROOT,
        run_dir=run_dir,
        suite=config.libero.task_suite_name,
        num_trials_per_task=config.libero.num_trials_per_task,
        host=config.runtime.server_host,
        port=config.runtime.server_port,
        policy_name=config.policy.name,
        checkpoint=config.policy.checkpoint,
        openpi_config=config.policy.openpi_config or "",
    )


def wait_for_tcp(
    host: str,
    port: int,
    timeout_seconds: int,
    process: Optional[subprocess.Popen] = None,
) -> None:
    deadline = time.time() + timeout_seconds
    last_error: Optional[OSError] = None
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Process exited before {host}:{port} became ready with code {process.returncode}.")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(2)
                sock.connect((host, port))
        except OSError as exc:
            last_error = exc
            time.sleep(2)
        else:
            return
    raise TimeoutError(f"Timed out waiting for {host}:{port}: {last_error}")


def build_env(config_path: Path, run_dir: Path, config) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "RUN_DIR": str(run_dir),
            "OPENPI_DIR": str(config.openpi_dir_path),
            "OPENPI_DATA_HOME": str(config.openpi_data_home_path),
            "UV_CACHE_DIR": str(REPO_ROOT / ".cache" / "uv"),
            "HOST": config.runtime.server_host,
            "PORT": str(config.runtime.server_port),
            "MUJOCO_GL": config.runtime.mujoco_gl,
            "POLICY_NAME": config.policy.name,
            "POLICY_BACKEND": config.policy.backend,
            "POLICY_CONFIG": config.policy.openpi_config or "",
            "POLICY_DIR": config.policy.checkpoint,
            "POLICY_CLIENT_ADAPTER": config.policy.client_adapter,
            "POLICY_REPLAN_STEPS": str(config.policy.replan_steps),
            "VIDEO_OUT_PATH": str(run_dir / "videos"),
            "LIBERO_RESIZE_SIZE": str(config.libero.resize_size),
            "LIBERO_NUM_STEPS_WAIT": str(config.libero.num_steps_wait),
            "LIBERO_SEED": str(config.libero.seed),
            "LIBERO_EVAL_CONFIG": str(config_path),
        }
    )
    if config.policy.server_command:
        env["POLICY_SERVER_CMD"] = render_template(config.policy.server_command, config, run_dir)
    if config.policy_server_cwd_path is not None:
        env["POLICY_SERVER_CWD"] = str(config.policy_server_cwd_path)
    for key, value in config.policy.server_env.items():
        env[key] = render_template(str(value), config, run_dir)
    return env


def terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def write_launcher_summary(path: Path, payload: Dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run(config_path: Path, keep_server: bool = False, attach_server_output: bool = False) -> int:
    config = load_eval_config(config_path)
    run_dir = ensure_run_dir(config)
    env = build_env(config_path, run_dir, config)

    dump_yaml(config.as_dict(), run_dir / "config.resolved.yaml")

    server_cmd = [str(repo_path("scripts", "run_policy_server.sh"))]
    if config.libero.client_command:
        client_cmd = ["bash", "-lc", render_template(config.libero.client_command, config, run_dir)]
    else:
        client_cmd = [
            str(repo_path("scripts", "run_libero_client_cpu.sh")),
            config.libero.task_suite_name,
            str(config.libero.num_trials_per_task),
            config.runtime.server_host,
            str(config.runtime.server_port),
            "--args.replan-steps",
            str(config.policy.replan_steps),
            "--args.resize-size",
            str(config.libero.resize_size),
            "--args.num-steps-wait",
            str(config.libero.num_steps_wait),
            "--args.seed",
            str(config.libero.seed),
        ]

    print(f"Run dir: {run_dir}")
    server_stdout = None if attach_server_output else subprocess.DEVNULL
    server: Optional[subprocess.Popen] = None
    client_exit_code: Optional[int] = None
    server_exit_code: Optional[int] = None
    start_server = config.policy.backend not in {"external", "none"}

    if start_server:
        print(f"Starting policy server: {' '.join(server_cmd)}")
        server = subprocess.Popen(server_cmd, cwd=REPO_ROOT, env=env, stdout=server_stdout, stderr=subprocess.STDOUT)
    else:
        print(f"Using external policy server at {config.runtime.server_host}:{config.runtime.server_port}")

    try:
        wait_for_tcp(
            config.runtime.server_host,
            config.runtime.server_port,
            config.runtime.server_ready_timeout_seconds,
            process=server,
        )
        print("Policy server is accepting TCP connections.")

        print(f"Starting LIBERO client: {' '.join(client_cmd)}")
        client = subprocess.run(client_cmd, cwd=REPO_ROOT, env=env, check=False)
        client_exit_code = client.returncode
        return client_exit_code
    finally:
        if server is None:
            server_exit_code = None
        elif keep_server:
            server_exit_code = server.poll()
        else:
            terminate_process(server)
            server_exit_code = server.returncode

        write_launcher_summary(
            run_dir / "summary.json",
            {
                "suite": config.libero.task_suite_name,
                "policy": config.policy.name,
                "policy_backend": config.policy.backend,
                "checkpoint": config.policy.checkpoint,
                "num_trials_per_task": config.libero.num_trials_per_task,
                "mujoco_gl": config.runtime.mujoco_gl,
                "jax_backend": None,
                "tpu_type": config.runtime.tpu,
                "run_dir": str(run_dir),
                "server_log": str(run_dir / "server.log"),
                "client_log": str(run_dir / "client.log"),
                "video_dir": str(run_dir / "videos"),
                "client_exit_code": client_exit_code,
                "server_exit_code": server_exit_code,
                "success_rate": None,
                "note": "OpenPI examples/libero/main.py logs success rate; parse client.log or add JSONL export for exact per-episode metrics.",
            },
        )
        print(f"Summary written to {run_dir / 'summary.json'}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to an eval YAML config.")
    parser.add_argument(
        "--keep-server",
        action="store_true",
        help="Leave the policy server running after the client exits.",
    )
    parser.add_argument(
        "--attach-server-output",
        action="store_true",
        help="Also stream server output to this terminal. Logs are always written to server.log.",
    )
    args = parser.parse_args(argv)

    try:
        return run(Path(args.config), keep_server=args.keep_server, attach_server_output=args.attach_server_output)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Launcher failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
