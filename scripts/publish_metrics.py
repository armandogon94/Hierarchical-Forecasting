#!/usr/bin/env python
"""Rebuild reports/metrics.jsonl and reports/compute.jsonl from EVERY run directory.

The single source of truth is derived, not hand-maintained: if reports/ is deleted,
this reconstructs it from runs/. Rows are deduplicated by
(model, reconciler, fold, level), with the most recent run winning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Scripts are invoked as `python scripts/x.py`, which puts scripts/ on sys.path --
# not the repo root. The project is deliberately not installed into site-packages
# (packages-at-root house style), so first-party imports need the root added here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import COMPUTE_KEY, METRIC_KEY, _merge  # noqa: E402
from cfg.schema import load_workflow  # noqa: E402
from utils.runs import append_jsonl, read_jsonl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Merge every runs/run_N/metrics.jsonl into the committed reports/ files."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    args = ap.parse_args(argv)

    cfg = load_workflow(args.config)
    runs = sorted(
        (p for p in Path(cfg.RESULTS.RUNS_DIR).glob("run_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_")[1]),
    )

    metrics: list[dict] = []
    compute: list[dict] = []
    for run in runs:
        metrics = _merge(metrics, read_jsonl(run / "metrics.jsonl"), METRIC_KEY)
        compute = _merge(compute, read_jsonl(run / "compute.jsonl"), COMPUTE_KEY)

    metrics = [r for r in metrics if r["dataset"] == cfg.DATA.DATASET]
    compute = [r for r in compute if r["dataset"] == cfg.DATA.DATASET]

    out = Path(cfg.RESULTS.METRICS_FILE)
    out.unlink(missing_ok=True)
    append_jsonl(out, metrics)

    suffix = "compute.jsonl" if cfg.DATA.DATASET == "m5-full" else "compute_sample.jsonl"
    cpath = out.parent / suffix
    cpath.unlink(missing_ok=True)
    append_jsonl(cpath, compute)

    models = sorted({r["model"] for r in metrics})
    print(f"OK  {len(runs)} run dirs -> {len(metrics)} metric rows, {len(compute)} compute rows")
    print(f"    models: {', '.join(models)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
