"""The results renderer must reject every non-publishable fixture dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_results_table import (
    FixtureDataInTableError,
    _finding_reconciliation,
    load_rows,
    per_level,
    table_compute,
    table_headline,
    table_per_level,
    table_reconciliation,
)
from utils.runs import append_jsonl


@pytest.mark.parametrize("dataset", ["m5-sample", "synthetic"])
def test_load_rows_refuses_fixture_dataset(tmp_path: Path, dataset: str) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps({"dataset": dataset}) + "\n", encoding="utf-8")

    with pytest.raises(FixtureDataInTableError, match=dataset):
        load_rows(path)


def test_reconciliation_status_hides_legacy_metric_values(tmp_path: Path) -> None:
    reason = "saved reconciled forecast unavailable; 05_reconcile.py was not run"
    base = {
        "dataset": "m5-full",
        "model": "LightGBM-Tweedie (direct)",
        "fold": "holdout",
        "reconciler": "none",
        "level": 1,
        "rmsse": 0.4,
        "wrmsse": 0.65,
    }
    legacy = {
        **base,
        "reconciler": "MinT(ols)",
        "rmsse": 0.5,
        "wrmsse": 0.66,
        "origin_weight_status": "NOT RECOMPUTABLE",
        "origin_weight_status_reason": reason,
    }
    rows = [base, legacy]
    companion = tmp_path / "reconciliation.jsonl"
    append_jsonl(
        companion,
        [
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "MinT(ols)",
                "wrmsse": 0.66,
                "delta_vs_base": 0.01,
                "scope": "full",
                "solve_s": 1.0,
                "peak_rss_gb": 2.0,
            }
        ],
    )

    assert per_level(rows, "LightGBM-Tweedie (direct)", reconciler="MinT(ols)") == {}
    table = table_reconciliation(companion, rows)
    assert "NOT RECOMPUTABLE" in table
    assert "| 0.6600 |" not in table
    assert "| 1.0 | 2.00 |" in table
    finding = _finding_reconciliation(companion, rows)
    assert "NOT RECOMPUTABLE" in finding
    assert "numbers are not republished" in finding


def test_generated_timings_use_one_decimal_place(tmp_path: Path) -> None:
    compute = tmp_path / "compute.jsonl"
    append_jsonl(
        compute,
        [
            {
                "model": "CrostonClassic",
                "fold": "holdout",
                "fit_s": 1.234,
                "predict_s": 2.345,
                "peak_rss_gb": 1.23,
                "ms_per_series": 0.3759,
                "device": "cpu",
            }
        ],
    )

    table = table_compute(compute)

    assert "| 3.6 | 1.23 | cpu | 0.4 |" in table
    assert "measured 349.0 s per 1,000 series" in table_headline([], {})


def test_reconciliation_finding_uses_four_decimal_metrics(tmp_path: Path) -> None:
    companion = tmp_path / "reconciliation.jsonl"
    append_jsonl(
        companion,
        [
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "BottomUp",
                "delta_vs_base": 0.00016,
                "scope": "full",
            },
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "MinT(ols)",
                "delta_vs_base": 0.00126,
                "scope": "full",
            },
        ],
    )

    finding = _finding_reconciliation(companion, [])

    assert "**+0.0002**" in finding
    assert "**+0.0013**" in finding


def test_reconciliation_finding_scopes_status_and_deltas_to_table_model_holdout(
    tmp_path: Path,
) -> None:
    companion = tmp_path / "reconciliation.jsonl"
    append_jsonl(
        companion,
        [
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "BottomUp",
                "delta_vs_base": 0.0,
                "scope": "full (42,840)",
            },
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "MinT(wls_var)",
                "delta_vs_base": 0.004702515,
                "scope": "full (42,840)",
            },
            {
                "dataset": "m5-full",
                "model": "ADIDA",
                "fold": "holdout",
                "reconciler": "MinT(ols)",
                "delta_vs_base": -0.5,
                "scope": "full (42,840)",
            },
        ],
    )
    metric_rows = [
        {
            "dataset": "m5-full",
            "model": "ADIDA",
            "fold": "holdout",
            "reconciler": "MinT(ols)",
            "origin_weight_status": "NOT RECOMPUTABLE",
        },
        {
            "dataset": "m5-full",
            "model": "LightGBM-Tweedie (direct)",
            "fold": "fold_4",
            "reconciler": "MinT(ols)",
            "origin_weight_status": "NOT RECOMPUTABLE",
        },
    ]

    finding = _finding_reconciliation(companion, metric_rows)

    assert "NOT RECOMPUTABLE" not in finding
    assert "**+0.0000** (`BottomUp`)" in finding
    assert "**+0.0047** (`MinT(wls_var)`)" in finding
    assert "-0.5000" not in finding


def test_per_level_table_drops_stale_reconciliation_status_when_measured() -> None:
    rows = [
        {
            "dataset": "m5-full",
            "model": "LightGBM-Tweedie (direct)",
            "fold": "holdout",
            "reconciler": "MinT(ols)",
            "level": 1,
            "rmsse": 0.402982491,
        }
    ]

    table = table_per_level(rows)

    assert "| + MinT(ols) |" in table
    assert "MinT(ols) (NOT RECOMPUTABLE)" not in table
