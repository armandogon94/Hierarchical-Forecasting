"""Auto-incrementing run directories -- a poor man's MLflow, and the right default.

``runs/run_0``, ``runs/run_1``, ... created per launch, never overwritten, with
``runs/latest`` pointed at the newest. House convention (REFERENCE-STYLE-GUIDE §1.5).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_RUN_DIR_RE = re.compile(r"^run_(\d+)$")


def next_run_index(runs_dir: Path) -> int:
    """Smallest unused run index in ``runs_dir``."""
    if not runs_dir.is_dir():
        return 0
    used = [int(m.group(1)) for p in runs_dir.iterdir() if (m := _RUN_DIR_RE.match(p.name))]
    return max(used) + 1 if used else 0


def create_run(runs_dir: str | Path, fold_names: list[str]) -> Path:
    """Create ``runs/run_N/`` with a subdirectory per fold and repoint ``runs/latest``.

    Returns the new run directory. ``runs/latest`` is a relative symlink so the
    tree stays portable; on a filesystem without symlinks it degrades to a text
    pointer file rather than failing the run.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / f"run_{next_run_index(runs_dir)}"
    run_dir.mkdir()
    for name in fold_names:
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    (run_dir / "forecasts").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    point_latest_at(runs_dir, run_dir)
    return run_dir


def point_latest_at(runs_dir: Path, run_dir: Path) -> None:
    """Repoint ``runs/latest`` at ``run_dir``, falling back to a pointer file."""
    latest = runs_dir / "latest"
    if latest.is_symlink() or latest.exists():
        if latest.is_dir() and not latest.is_symlink():
            (latest / "TARGET").write_text(run_dir.name + "\n", encoding="utf-8")
            return
        latest.unlink()
    try:
        latest.symlink_to(run_dir.name, target_is_directory=True)
    except OSError:
        latest.mkdir()
        (latest / "TARGET").write_text(run_dir.name + "\n", encoding="utf-8")


def resolve_run(spec: str | Path) -> Path:
    """Resolve a run directory, following the ``latest`` pointer-file fallback."""
    p = Path(spec)
    target = p / "TARGET"
    if p.is_dir() and target.is_file():
        return p.parent / target.read_text(encoding="utf-8").strip()
    return p


def append_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to a JSONL file with SORTED KEYS and fixed float formatting.

    Sorted keys plus a deterministic row order is what makes AC #18 (byte-identical
    ``metrics.jsonl`` across two runs at seed 1337) achievable at all.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def write_jsonl_atomic(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Replace a JSONL file only after its complete successor exists beside it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.unlink(missing_ok=True)
    append_jsonl(temporary, rows)
    temporary.replace(destination)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts. Missing file -> empty list."""
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def report_companion_path(metrics_path: str | Path, companion: str) -> Path:
    """Return the dataset-matched companion beside a ``metrics*.jsonl`` file.

    ``metrics.jsonl`` maps to ``compute.jsonl``/``reconciliation.jsonl``;
    ``metrics_sample.jsonl`` maps to ``compute_sample.jsonl``; and
    ``metrics_synthetic.jsonl`` maps to ``compute_synthetic.jsonl``. Deriving the
    suffix from the configured metrics path prevents one fixture run from overwriting
    another fixture's evidence.
    """
    path = Path(metrics_path)
    if not path.stem.startswith("metrics"):
        msg = f"metrics file must start with 'metrics', got {path.name!r}"
        raise ValueError(msg)
    suffix = path.stem.removeprefix("metrics")
    return path.with_name(f"{companion}{suffix}.jsonl")
