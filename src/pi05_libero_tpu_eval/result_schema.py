"""JSON result records for LIBERO evaluation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import mean
from typing import Iterable, Optional, Union


@dataclass
class EpisodeResult:
    suite: str
    task_id: int
    task_description: str
    episode_idx: int
    seed: int
    success: bool
    steps: int
    exception: Optional[str]
    video_path: Optional[str]
    policy: str
    checkpoint: str

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass
class Summary:
    suite: str
    policy: str
    checkpoint: str
    num_tasks: int
    num_episodes: int
    num_successes: int
    success_rate: Optional[float]
    mean_steps: Optional[float]
    num_exceptions: int
    mujoco_gl: str
    jax_backend: Optional[str]
    tpu_type: str

    @classmethod
    def from_episode_results(
        cls,
        *,
        suite: str,
        policy: str,
        checkpoint: str,
        num_tasks: int,
        mujoco_gl: str,
        tpu_type: str,
        episodes: Iterable[EpisodeResult],
        jax_backend: Optional[str] = None,
    ) -> "Summary":
        episode_list = list(episodes)
        successes = sum(1 for episode in episode_list if episode.success)
        exceptions = sum(1 for episode in episode_list if episode.exception)
        steps = [episode.steps for episode in episode_list]
        return cls(
            suite=suite,
            policy=policy,
            checkpoint=checkpoint,
            num_tasks=num_tasks,
            num_episodes=len(episode_list),
            num_successes=successes,
            success_rate=(successes / len(episode_list)) if episode_list else None,
            mean_steps=mean(steps) if steps else None,
            num_exceptions=exceptions,
            mujoco_gl=mujoco_gl,
            jax_backend=jax_backend,
            tpu_type=tpu_type,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def append_jsonl(path: Union[str, Path], episode: EpisodeResult) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(episode.to_json_line())
        handle.write("\n")


def write_json(path: Union[str, Path], payload: object) -> None:
    if hasattr(payload, "__dataclass_fields__"):
        data = asdict(payload)  # type: ignore[arg-type]
    else:
        data = payload
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
