"""``run_meta.json`` -- the provenance record that makes a number citable.

Every run directory carries the git SHA, the dirty flag, a UTC timestamp,
the resolved config, library versions, the platform string and the accelerator.
A number without one of these is not a result, it is a rumour.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

_TRACKED_LIBS = (
    "duckdb",
    "polars",
    "numpy",
    "scipy",
    "statsforecast",
    "mlforecast",
    "hierarchicalforecast",
    "neuralforecast",
    "utilsforecast",
    "lightgbm",
    "torch",
    "pytorch-lightning",
    "mambapy",
    "mlflow",
    "optuna",
)


def _git(*args: str) -> str:
    """Run a git command, returning '' when git is unavailable or this is not a repo."""
    try:
        out = subprocess.run(  # noqa: S603 -- fixed argv, no shell, no user input
            ["git", *args],  # noqa: S607 -- git resolved from PATH is intended here
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def git_sha() -> str:
    """Short git SHA of HEAD, or ``'unknown'`` outside a repo."""
    return _git("rev-parse", "--short=12", "HEAD") or "unknown"


def git_dirty() -> bool:
    """True when the working tree has uncommitted changes."""
    return bool(_git("status", "--porcelain"))


def library_versions() -> dict[str, str]:
    """Installed versions of every library whose numerics could move a result."""
    out: dict[str, str] = {}
    for name in _TRACKED_LIBS:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def hardware_string() -> str:
    """A one-line hardware description for a results-table caption."""
    return (
        f"{platform.machine()} · {psutil.cpu_count(logical=True)} cores · "
        f"{psutil.virtual_memory().total / 1024**3:.0f} GB RAM · "
        f"{platform.system()} {platform.release()}"
    )


def build_run_meta(
    *,
    config: dict[str, Any],
    config_path: str,
    seed: int,
    accelerator: str,
    stage: str,
) -> dict[str, Any]:
    """Assemble the run_meta payload. Pure: writes nothing."""
    return {
        "stage": stage,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "utc_ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": config_path,
        "config": config,
        "seed": seed,
        "accelerator": accelerator,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "hardware": hardware_string(),
        "libraries": library_versions(),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("FORECAST_", "PYTORCH_", "OMP_", "MLFLOW_"))
        },
    }


def write_run_meta(path: Path, meta: dict[str, Any]) -> Path:
    """Write run_meta.json with sorted keys so two runs diff cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return path
