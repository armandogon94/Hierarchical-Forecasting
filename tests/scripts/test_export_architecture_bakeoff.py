from __future__ import annotations

import pytest

from scripts.export_architecture_bakeoff import (
    _measurement_manifest,
    aggregate_model,
    compare_deep_to_lightgbm,
    summarize,
)


def _metric(
    model: str,
    seed: int,
    fold: str,
    *,
    wrmsse: float,
    level: int = 1,
    rmsse: float | None = None,
) -> dict[str, object]:
    return {
        "dataset": "m5-full",
        "model": model,
        "seed": seed,
        "fold": fold,
        "level": level,
        "reconciler": "none",
        "wrmsse": wrmsse,
        "rmsse": wrmsse if rmsse is None else rmsse,
    }


def test_summarize_reports_sample_uncertainty() -> None:
    summary = summarize([1.0, 2.0, 3.0])

    assert summary["n"] == 3
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["std"] == pytest.approx(1.0)
    assert summary["ci95_low"] < 2.0 < summary["ci95_high"]


def test_aggregate_model_keeps_fold_and_seed_spread_separate() -> None:
    rows = [
        _metric("DLinear", 1, "fold_1", wrmsse=1.0),
        _metric("DLinear", 1, "fold_2", wrmsse=1.2),
        _metric("DLinear", 1, "holdout", wrmsse=0.9),
        _metric("DLinear", 2, "fold_1", wrmsse=1.2),
        _metric("DLinear", 2, "fold_2", wrmsse=1.4),
        _metric("DLinear", 2, "holdout", wrmsse=1.1),
    ]

    result = aggregate_model(
        rows, "DLinear", final_seeds=(1, 2), rolling_folds=("fold_1", "fold_2")
    )

    assert result["rolling"]["mean"] == pytest.approx(1.2)
    assert result["rolling"]["seed_std"] == pytest.approx(0.1414213562)
    assert result["rolling"]["fold_std"] == pytest.approx(0.1414213562)
    assert result["holdout"]["mean"] == pytest.approx(1.0)


def test_comparison_requires_gap_to_exceed_combined_fold_spread() -> None:
    lightgbm = {
        "levels": {
            "1": {"rolling": {"mean": 0.8, "fold_std": 0.05}},
            "2": {"rolling": {"mean": 0.9, "fold_std": 0.04}},
        }
    }
    deep = {
        "DLinear": {
            "levels": {
                "1": {"rolling": {"mean": 0.7, "fold_std": 0.05}},
                "2": {"rolling": {"mean": 0.85, "fold_std": 0.04}},
            }
        }
    }

    result = compare_deep_to_lightgbm(deep, lightgbm)

    by_level = {row["level"]: row for row in result["comparisons"]}
    assert by_level[1]["beats_beyond_fold_spread"] is True
    assert by_level[2]["beats_beyond_fold_spread"] is False
    assert result["deep_models_beating_at_any_level"] == ["DLinear"]


def test_measurement_manifest_references_sources_without_copying_rows() -> None:
    manifest = _measurement_manifest(
        base_count=1080,
        compute_count=90,
        reconciliation_count=300,
    )

    assert manifest == {
        "base_by_seed_fold_level": {
            "path": "reports/architecture_bakeoff_measurements.jsonl",
            "rows": 1080,
        },
        "compute_by_seed_fold": {
            "path": "reports/compute.jsonl",
            "rows": 90,
        },
        "reconciliation_by_seed_fold": {
            "path": "reports/reconciliation.jsonl",
            "rows": 300,
        },
    }
