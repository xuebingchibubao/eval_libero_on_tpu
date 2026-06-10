"""Configuration loading for LIBERO policy eval runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .paths import REPO_ROOT, expand_path


SUPPORTED_SUITES = {
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
}

SUPPORTED_POLICY_BACKENDS = {
    "openpi",
    "openpi_checkpoint",
    "command",
    "custom_command",
    "external",
    "none",
}


@dataclass
class RuntimeConfig:
    tpu: str = "v6e"
    policy_device: str = "tpu"
    simulator_device: str = "cpu"
    mujoco_gl: str = "osmesa"
    server_host: str = "127.0.0.1"
    server_port: int = 8000
    server_ready_timeout_seconds: int = 900
    openpi_dir: str = "external/openpi"
    openpi_data_home: str = ".cache/openpi"


@dataclass
class PolicyConfig:
    backend: str = "openpi_checkpoint"
    framework: str = "jax"
    name: str = "pi05_libero"
    checkpoint: str = "gs://openpi-assets/checkpoints/pi05_libero"
    openpi_config: Optional[str] = "pi05_libero"
    server_command: Optional[str] = None
    server_cwd: Optional[str] = None
    server_env: Dict[str, str] = field(default_factory=dict)
    client_adapter: str = "openpi_libero"
    action_chunk: bool = True
    replan_steps: int = 5


@dataclass
class LiberoConfig:
    task_suite_name: str = "libero_spatial"
    num_trials_per_task: int = 1
    seed: int = 7
    resize_size: int = 224
    num_steps_wait: int = 10
    video_out_path: str = "outputs/smoke_libero_spatial/videos"
    client_command: Optional[str] = None


@dataclass
class OutputsConfig:
    root_dir: str = "outputs"
    run_dir: Optional[str] = None
    save_videos: bool = True
    save_logs: bool = True
    save_summary_json: bool = True


@dataclass
class EvalConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    libero: LiberoConfig = field(default_factory=LiberoConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)

    def validate(self) -> None:
        if self.runtime.simulator_device != "cpu":
            raise ValueError("runtime.simulator_device must be 'cpu'. LIBERO/MuJoCo simulation is CPU-hosted.")
        if self.policy.backend not in SUPPORTED_POLICY_BACKENDS:
            raise ValueError(
                f"Unsupported policy backend {self.policy.backend!r}. "
                f"Expected one of {sorted(SUPPORTED_POLICY_BACKENDS)}."
            )
        if self.policy.backend in {"openpi", "openpi_checkpoint"}:
            if not self.policy.openpi_config:
                raise ValueError("policy.openpi_config is required for OpenPI checkpoint backends.")
            if not self.policy.checkpoint:
                raise ValueError("policy.checkpoint is required for OpenPI checkpoint backends.")
        if self.policy.backend in {"command", "custom_command"} and not self.policy.server_command:
            raise ValueError("policy.server_command is required for command policy backends.")
        if self.libero.task_suite_name not in SUPPORTED_SUITES:
            raise ValueError(
                f"Unsupported LIBERO suite {self.libero.task_suite_name!r}. "
                f"Expected one of {sorted(SUPPORTED_SUITES)}."
            )
        if self.libero.num_trials_per_task < 1:
            raise ValueError("libero.num_trials_per_task must be >= 1.")
        if self.policy.replan_steps < 1:
            raise ValueError("policy.replan_steps must be >= 1.")
        if self.libero.resize_size < 1:
            raise ValueError("libero.resize_size must be >= 1.")
        if self.libero.num_steps_wait < 0:
            raise ValueError("libero.num_steps_wait must be >= 0.")

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def openpi_dir_path(self) -> Path:
        return expand_path(self.runtime.openpi_dir, REPO_ROOT)

    @property
    def openpi_data_home_path(self) -> Path:
        return expand_path(self.runtime.openpi_data_home, REPO_ROOT)

    @property
    def policy_server_cwd_path(self) -> Optional[Path]:
        if not self.policy.server_cwd:
            return None
        return expand_path(self.policy.server_cwd, REPO_ROOT)

    @property
    def output_root_path(self) -> Path:
        return expand_path(self.outputs.root_dir, REPO_ROOT)

    @property
    def configured_run_dir_path(self) -> Optional[Path]:
        if not self.outputs.run_dir:
            return None
        return expand_path(self.outputs.run_dir, REPO_ROOT)


def _section(data: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = data.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Config section {key!r} must be a mapping.")
    return value


def eval_config_from_mapping(data: Dict[str, Any]) -> EvalConfig:
    config = EvalConfig(
        runtime=RuntimeConfig(**_section(data, "runtime")),
        policy=PolicyConfig(**_section(data, "policy")),
        libero=LiberoConfig(**_section(data, "libero")),
        outputs=OutputsConfig(**_section(data, "outputs")),
    )
    config.validate()
    return config


def load_eval_config(path: Union[str, Path]) -> EvalConfig:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - depends on host env
        raise RuntimeError("PyYAML is required to load YAML configs. Install with `pip install -e .`.") from exc

    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Top-level config in {config_path} must be a mapping.")
    return eval_config_from_mapping(data)


def dump_yaml(data: Dict[str, Any], path: Union[str, Path]) -> None:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - depends on host env
        raise RuntimeError("PyYAML is required to write YAML configs. Install with `pip install -e .`.") from exc

    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
