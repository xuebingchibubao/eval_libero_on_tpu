"""Launch OpenPI policy server and LIBERO client from a YAML config."""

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
            "POLICY_CONFIG": config.policy.openpi_config,
            "POLICY_DIR": config.policy.checkpoint,
            "VIDEO_OUT_PATH": str(run_dir / "videos"),
            "PI05_EVAL_CONFIG": str(config_path),
        }
    )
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

    server_cmd = [str(repo_path("scripts", "run_policy_server_tpu.sh"))]
    client_cmd = [
        str(repo_path("scripts", "run_libero_client_cpu.sh")),
        config.libero.task_suite_name,
        str(config.libero.num_trials_per_task),
        config.runtime.server_host,
        str(config.runtime.server_port),
    ]

    print(f"Run dir: {run_dir}")
    print(f"Starting policy server: {' '.join(server_cmd)}")
    server_stdout = None if attach_server_output else subprocess.DEVNULL
    server = subprocess.Popen(server_cmd, cwd=REPO_ROOT, env=env, stdout=server_stdout, stderr=subprocess.STDOUT)
    client_exit_code: int | None = None
    server_exit_code: int | None = None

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
        if keep_server:
            server_exit_code = server.poll()
        else:
            terminate_process(server)
            server_exit_code = server.returncode

        write_launcher_summary(
            run_dir / "summary.json",
            {
                "suite": config.libero.task_suite_name,
                "policy": config.policy.name,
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
