"""Path helpers for repository-relative files."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union


REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def expand_path(value: Union[str, Path], base: Optional[Path] = None) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base or REPO_ROOT).joinpath(path)
