"""Dynamic task loader for RoboDojo."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import yaml


def load_task_class(task_name: str):
    module_name = f"{__package__}.tasks.{task_name}"
    if importlib.util.find_spec(module_name) is None:
        raise ModuleNotFoundError(f"Could not resolve task {task_name!r}")
    task_module = importlib.import_module(module_name)
    if not hasattr(task_module, task_name):
        raise ModuleNotFoundError(f"Could not resolve task class {task_name!r}")
    return task_name, getattr(task_module, task_name)


def task_config_path(config_dir: str | Path, task_name: str) -> Path:
    return Path(config_dir) / f"{task_name}.yml"


def unsupported_reason(config_path: Path) -> str | None:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if config.get("Fluid"):
        return "liquid tasks require GPU particle simulation, which is not supported by this evaluation runner"
    return None
