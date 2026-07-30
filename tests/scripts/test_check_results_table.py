"""The results renderer must reject every non-publishable fixture dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_results_table import (
    FixtureDataInTableError,
    _finding_reconciliation,
    load_result_rows,
    load_rows,
    per_level,
    table_compute,
    table_headline,
    table_per_level,
    table_reconciliation,
)
from utils.runs import append_jsonl


def _table_row(table: str, label: str) -> list[str]:
    """Return stripped Markdown cells for the row whose first cell matches label."""
    row = next(line for line in table.splitlines() if line.startswith(f"| {label} |"))
    return [cell.strip() for cell in row.strip("|").split("|")]


@pytest.mark.parametrize("dataset", ["m5-sample", "synthetic"])
def test_load_rows_refuses_fixture_dataset(tmp_path: Path, dataset: str) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps({"dataset": dataset}) + "\n", encoding="utf-8")

    with pytest.raises(FixtureDataInTableError, match=dataset):
        load_rows(path)


def test_load_result_rows_merges_architecture_archive(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "metrics.jsonl").write_text(
        json.dumps({"dataset": "m5-full", "model": "SeasonalNaive(7)"}) + "\n",
        encoding="utf-8",
    )
    (reports / "architecture_bakeoff_measurements.jsonl").write_text(
        json.dumps({"dataset": "m5-full", "model": "LightGBM-Tweedie (direct)"}) + "\n",
        encoding="utf-8",
    )

    rows = load_result_rows(reports)

    assert [row["model"] for row in rows] == [
        "SeasonalNaive(7)",
        "LightGBM-Tweedie (direct)",
    ]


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
    assert "not measured: no full-panel metric artifact" in table_headline([], {})


def test_unrun_headline_models_explain_every_missing_measurement() -> None:
    table = table_headline([], {})

    for model in ("AutoETS",):
        cells = _table_row(table, model)
        assert len(cells) == 10
        assert all(cells[index] for index in range(3, 10))
        assert all("not measured:" in cells[index] for index in range(3, 9))
        assert cells[9].startswith("not applicable:")


def test_compute_table_explains_all_four_unavailable_stage_cells(tmp_path: Path) -> None:
    compute = tmp_path / "compute.jsonl"
    compute.write_text("", encoding="utf-8")

    table = table_compute(compute)
    download = _table_row(table, "download m5.zip (48 MB)")
    prepare = _table_row(table, "prepare (CSV→Parquet, 59,181,090 rows)")
    hierarchy = _table_row(table, "build hierarchy + S + weight parity")

    assert download[3] == "not measured: downloader did not record peak RSS"
    assert download[5] == "not applicable: no per-series inference"
    assert prepare[5] == "not applicable: no per-series inference"
    assert hierarchy[5] == "not applicable: no per-series inference"


def test_reconciliation_table_explains_base_and_failed_method_cells(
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
                "reconciler": "TopDown(fp)",
                "coherence": None,
                "wrmsse": None,
                "delta_vs_base": None,
                "scope": "not applicable",
                "note": "requires a strict hierarchy",
                "solve_s": 1.0,
                "peak_rss_gb": 0.0,
            }
        ],
    )
    metric_rows = [
        {
            "dataset": "m5-full",
            "model": "LightGBM-Tweedie (direct)",
            "fold": "holdout",
            "reconciler": "none",
            "level": 1,
            "rmsse": 0.4,
            "wrmsse": 0.65,
        },
        {
            "dataset": "m5-full",
            "model": "LightGBM-Tweedie (direct)",
            "fold": "holdout",
            "reconciler": "none",
            "level": 12,
            "rmsse": 0.9,
            "wrmsse": 0.65,
        },
    ]

    table = table_reconciliation(companion, metric_rows)
    base = _table_row(table, "base (unreconciled)")
    failed = _table_row(table, "TopDown(fp)")

    assert base[2] == "not measured: base residual was not recorded"
    assert base[4] == "reference, not a measurement"
    assert base[7] == "not applicable: no reconciliation solve"
    assert base[8] == "not measured: no standalone reconciliation process"
    assert all(failed[index].startswith("not measured:") for index in range(2, 7))
    assert failed[7] == "1.0"
    assert failed[8] == "not measured: failed method has no process RSS measurement"


def test_reconciliation_table_aggregates_final_seed_rows(tmp_path: Path) -> None:
    companion = tmp_path / "reconciliation.jsonl"
    append_jsonl(
        companion,
        [
            {
                "dataset": "m5-full",
                "model": "LightGBM-Tweedie (direct)",
                "seed": seed,
                "fold": "holdout",
                "reconciler": "BottomUp",
                "coherence": 0.0,
                "wrmsse": wrmsse,
                "delta_vs_base": delta,
                "lvl1_rmsse": wrmsse - 0.1,
                "lvl12_rmsse": wrmsse + 0.1,
                "scope": "full",
                "solve_s": solve_s,
                "peak_rss_gb": peak_rss_gb,
            }
            for seed, wrmsse, delta, solve_s, peak_rss_gb in (
                (1337, 0.6, 0.0, 1.0, 2.0),
                (2027, 0.8, 0.1, 3.0, 4.0),
            )
        ],
    )

    cells = _table_row(table_reconciliation(companion, []), "BottomUp")

    assert cells[3] == "0.7000"
    assert cells[4] == "+0.0500"
    assert cells[5] == "0.6000"
    assert cells[6] == "0.8000"
    assert cells[7] == "2.0"
    assert cells[8] == "4.00"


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
