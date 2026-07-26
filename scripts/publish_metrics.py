#!/usr/bin/env python
"""Rebuild a dataset report from corrected run rows without losing reconciliation.

Run-local ``metrics_origin_weights.jsonl`` is preferred over legacy ``metrics.jsonl``.
Existing reconciliation rows are preserved because their forecast arrays were not
saved; silently deleting them would make a reporting command destructive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Scripts are invoked as `python scripts/x.py`, which puts scripts/ on sys.path --
# not the repo root. The project is deliberately not installed into site-packages
# (packages-at-root house style), so first-party imports need the root added here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import (
    COMPUTE_KEY,
    METRIC_KEY,
    NOT_RECOMPUTABLE_REASON,
    NOT_RECOMPUTABLE_STATUS,
    MetricWeightProvenanceError,
    _merge,
    assert_metric_weight_provenance,
    coverage_label,
)
from cfg.schema import WorkflowConfig, load_hierarchy_config, load_workflow
from utils.runs import read_jsonl, report_companion_path, write_jsonl_atomic

CORRECTED_METRICS_NAME = "metrics_origin_weights.jsonl"


class ReconciliationTruncationError(RuntimeError):
    """Publishing would discard an existing reconciliation metric row."""


class BaseMetricTruncationError(RuntimeError):
    """Corrected run rows do not cover the run's complete base-metric key set."""


class PublicationInputError(RuntimeError):
    """No run-local metric source is available for a report rebuild."""


def _run_dataset(run: Path) -> str | None:
    """Return a run's recorded dataset, falling back to its metric rows."""
    meta = run / "run_meta.json"
    if meta.is_file():
        try:
            return str(json.loads(meta.read_text(encoding="utf-8"))["config"]["DATA"]["DATASET"])
        except (KeyError, json.JSONDecodeError, TypeError):
            pass
    rows = read_jsonl(run / CORRECTED_METRICS_NAME) or read_jsonl(run / "metrics.jsonl")
    datasets = {str(row.get("dataset")) for row in rows if row.get("dataset") is not None}
    return next(iter(datasets)) if len(datasets) == 1 else None


def matching_runs(cfg: WorkflowConfig) -> list[Path]:
    """Every numbered run with metrics for the active dataset, oldest first."""
    return sorted(
        (
            path
            for path in Path(cfg.RESULTS.RUNS_DIR).glob("run_*")
            if path.is_dir()
            and (path / "metrics.jsonl").is_file()
            and _run_dataset(path) == cfg.DATA.DATASET
        ),
        key=lambda path: int(path.name.split("_")[1]),
    )


def _metric_source(run: Path) -> Path:
    """Prefer explicitly corrected rows, otherwise use a provenance-valid new run."""
    corrected = run / CORRECTED_METRICS_NAME
    return corrected if corrected.is_file() else run / "metrics.jsonl"


def _normalise_coverage(
    rows: list[dict[str, Any]],
    *,
    total_series: int,
) -> list[dict[str, Any]]:
    """Replace every caller-supplied coverage claim with row-derived text."""
    normalised: list[dict[str, Any]] = []
    for row in rows:
        updated = dict(row)
        updated["coverage"] = coverage_label(
            n_series=int(row["n_series"]),
            total_series=total_series,
            n_series_excluded=int(row["n_series_excluded"]),
            weight_covered=float(row["weight_covered"]),
        )
        normalised.append(updated)
    return normalised


def publish(cfg: WorkflowConfig, runs: list[Path]) -> tuple[int, int]:
    """Publish corrected base rows plus every pre-existing reconciliation row."""
    if not runs:
        msg = f"{cfg.RESULTS.RUNS_DIR}: refusing to publish {cfg.DATA.DATASET!r} with zero runs"
        raise PublicationInputError(msg)
    out = Path(cfg.RESULTS.METRICS_FILE)
    existing = read_jsonl(out)
    preserved_reconciliation: list[dict[str, Any]] = []
    for row in existing:
        if row.get("dataset") != cfg.DATA.DATASET or row.get("reconciler") == "none":
            continue
        preserved = dict(row)
        try:
            assert_metric_weight_provenance(cfg, [row], source=str(out))
        except MetricWeightProvenanceError:
            preserved["origin_weight_status"] = NOT_RECOMPUTABLE_STATUS
            preserved["origin_weight_status_reason"] = NOT_RECOMPUTABLE_REASON
        preserved_reconciliation.append(preserved)
    preserved_keys = {tuple(row[key] for key in METRIC_KEY) for row in preserved_reconciliation}

    metrics = list(preserved_reconciliation)
    compute: list[dict[str, Any]] = []
    for run in runs:
        source = _metric_source(run)
        fresh = [row for row in read_jsonl(source) if row.get("dataset") == cfg.DATA.DATASET]
        assert_metric_weight_provenance(cfg, fresh, source=str(source))
        legacy_base_keys = {
            tuple(row[key] for key in METRIC_KEY)
            for row in read_jsonl(run / "metrics.jsonl")
            if row.get("dataset") == cfg.DATA.DATASET and row.get("reconciler") == "none"
        }
        fresh_base_keys = {
            tuple(row[key] for key in METRIC_KEY)
            for row in fresh
            if row.get("reconciler") == "none"
        }
        if not legacy_base_keys or fresh_base_keys != legacy_base_keys:
            missing = legacy_base_keys - fresh_base_keys
            extra = fresh_base_keys - legacy_base_keys
            msg = (
                f"{source}: corrected base keys do not match {run / 'metrics.jsonl'} "
                f"(expected={len(legacy_base_keys)}, actual={len(fresh_base_keys)}, "
                f"missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]})"
            )
            raise BaseMetricTruncationError(msg)
        metrics = _merge(metrics, fresh, METRIC_KEY)
        fresh_compute = [
            row
            for row in read_jsonl(run / "compute.jsonl")
            if row.get("dataset") == cfg.DATA.DATASET
        ]
        compute = _merge(compute, fresh_compute, COMPUTE_KEY)

    final_keys = {tuple(row[key] for key in METRIC_KEY) for row in metrics}
    missing_reconciliation = preserved_keys - final_keys
    if missing_reconciliation:
        sample = sorted(missing_reconciliation)[:3]
        msg = (
            f"{out}: refusing to drop {len(missing_reconciliation)} existing "
            f"reconciliation rows, including {sample}"
        )
        raise ReconciliationTruncationError(msg)

    hierarchy = load_hierarchy_config(cfg.HIERARCHY.SPEC_FILE)
    total_series = sum(level.n_series for level in hierarchy.levels)
    metrics = _normalise_coverage(metrics, total_series=total_series)

    write_jsonl_atomic(out, metrics)
    cpath = report_companion_path(out, "compute")
    write_jsonl_atomic(cpath, compute)
    return len(metrics), len(compute)


def main(argv: list[str] | None = None) -> int:
    """Merge matching run directories into the configured committed report."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    args = ap.parse_args(argv)

    cfg = load_workflow(args.config)
    runs = matching_runs(cfg)
    metric_count, compute_count = publish(cfg, runs)

    metrics = read_jsonl(cfg.RESULTS.METRICS_FILE)
    base = [row for row in metrics if row.get("reconciler") == "none"]
    reconciliation = [row for row in metrics if row.get("reconciler") != "none"]
    models = sorted({str(row["model"]) for row in base})
    print(
        f"OK  {len(runs)} run dirs -> {metric_count} metric rows "
        f"({len(base)} base + {len(reconciliation)} preserved reconciliation), "
        f"{compute_count} compute rows"
    )
    print(f"    models: {', '.join(models)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
