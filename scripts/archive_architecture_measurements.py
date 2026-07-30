#!/usr/bin/env python
"""Move final multi-seed bakeoff rows into a bounded dedicated JSONL source."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfg.model_registry import load_model_catalog
from utils.runs import read_jsonl, write_jsonl_atomic

ARCHITECTURE_MODELS = {
    "SeasonalNaive(7)",
    "LightGBM-Tweedie (direct)",
    "DLinear",
    "N-HiTS",
    "PatchTST",
    "MambaSSM",
}
STABLE_RECONCILERS = {"BottomUp", "MinT(ols)", "MinT(wls_struct)"}
PUBLISHED_RECONCILIATION_MODEL = "LightGBM-Tweedie (direct)"
PUBLISHED_RECONCILIATION_FOLD = "holdout"


def _key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("model"),
        row.get("seed", 1337),
        row.get("fold"),
        row.get("level"),
        row.get("reconciler"),
    )


def _publishable_architecture_row(row: dict[str, Any]) -> bool:
    reconciler = row.get("reconciler")
    return reconciler == "none" or (
        row.get("model") == PUBLISHED_RECONCILIATION_MODEL
        and row.get("fold") == PUBLISHED_RECONCILIATION_FOLD
        and reconciler in STABLE_RECONCILERS
    )


def partition_measurements(
    current_rows: list[dict[str, Any]],
    archived_rows: list[dict[str, Any]],
    *,
    models: set[str],
    final_seeds: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return retained general rows and a deduplicated architecture archive."""
    retained: list[dict[str, Any]] = []
    moving: list[dict[str, Any]] = []
    for row in current_rows:
        if (
            row.get("dataset") == "m5-full"
            and row.get("model") in models
            and row.get("seed") in final_seeds
        ):
            if _publishable_architecture_row(row):
                moving.append(row)
        else:
            retained.append(row)
    archive_by_key = {_key(row): row for row in archived_rows if _publishable_architecture_row(row)}
    archive_by_key.update({_key(row): row for row in moving})
    archived = sorted(
        archive_by_key.values(),
        key=lambda row: tuple("" if value is None else str(value) for value in _key(row)),
    )
    return retained, archived


def main() -> int:
    """Archive the configured final rows atomically."""
    root = Path(__file__).resolve().parents[1]
    source = root / "reports/metrics.jsonl"
    archive = root / "reports/architecture_bakeoff_measurements.jsonl"
    catalog = load_model_catalog()
    retained, archived = partition_measurements(
        read_jsonl(source),
        read_jsonl(archive),
        models=ARCHITECTURE_MODELS,
        final_seeds=set(catalog.tracking.final_seeds),
    )
    write_jsonl_atomic(archive, archived)
    write_jsonl_atomic(source, retained)
    print(
        f"archived {len(archived)} architecture rows; retained {len(retained)} general metric rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
