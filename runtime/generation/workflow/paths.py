"""Project-local path helpers.

This is a small replacement for the old project's heavier workflow
standardization layer. It keeps paths relative to the extracted repository by
default while allowing machine-specific overrides through environment vars.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, os.PathLike[str]]


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_env_path(name: str, default: PathLike) -> Path:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    return Path(default).expanduser().resolve()


PROJECT_ROOT = get_env_path("ATTR_VERGENCE_ROOT", _default_project_root())
SOURCES_ROOT = PROJECT_ROOT / "sources_root"
CONFIG_ROOT = PROJECT_ROOT / "configs"
LOG_ROOT = get_env_path("ATTR_VERGENCE_LOG_ROOT", PROJECT_ROOT / "logs")
CHECKPOINT_ROOT = get_env_path("ATTR_VERGENCE_CHECKPOINT_ROOT", PROJECT_ROOT / "checkpoints")


def resolve_path(path: Optional[PathLike], base: Optional[PathLike] = None) -> Optional[Path]:
    if path is None:
        return None

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    root = Path(base).expanduser() if base is not None else PROJECT_ROOT
    return (root / candidate).resolve()
