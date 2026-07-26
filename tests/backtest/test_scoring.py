"""Scoring-context invariants that make future-derived weights impossible."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backtest.engine import (
    MetricWeightProvenanceError,
    _publish,
    assert_metric_weight_provenance,
    metric_rows,
)
from backtest.scoring import WeightWindowMismatchError, build_context
from cfg.schema import load_workflow
from datasets.folds import Fold
from hierarchy.build import build_all
from hierarchy.weights import clear_weights_cache, weights_for_cutoff
from metrics.wrmsse import WrmsseResult
from utils.runs import append_jsonl, read_jsonl


def test_scoring_context_carries_fold_local_weight_window_and_rejects_mismatch() -> None:
    required = (
        "data/sample/items.parquet",
        "data/sample/sales_long.parquet",
        "data/sample/prices_daily.parquet",
        "data/sample/weights_evaluation.parquet",
    )
    missing = [path for path in required if not Path(path).is_file()]
    if missing:
        pytest.skip(
            "needs the local-only data/sample fixture "
            f"({', '.join(missing)} missing; restore it before running sample integration tests)"
        )
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    spec, s, report = build_all("cfg/workflow_m5_sample.yaml")
    assert report.passed
    clear_weights_cache()

    fold = Fold(name="fold_1", train_end=660, horizon=28)
    weights = weights_for_cutoff(cfg, spec, s, fold.train_end)
    ctx = build_context(
        cfg,
        spec,
        s,
        weights,
        fold,
    )
    assert ctx.weight_window == (633, 660)

    future_cutoff = 688
    future_weights = weights_for_cutoff(cfg, spec, s, future_cutoff)
    assert float(np.abs(weights - future_weights).sum()) > 0.0
    with pytest.raises(WeightWindowMismatchError, match="fold_1"):
        build_context(
            cfg,
            spec,
            s,
            future_weights,
            fold,
        )

    with pytest.raises(WeightWindowMismatchError, match="no recorded"):
        build_context(
            cfg,
            spec,
            s,
            np.asarray(weights),
            fold,
        )


def test_metric_rows_record_the_weight_window_on_every_level() -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    fold = Fold(name="fold_1", train_end=660, horizon=28)
    result = WrmsseResult(
        wrmsse=1.25,
        per_level={1: 1.0, 12: 1.5},
        n_series_scored={1: 1, 12: 200},
        n_series_excluded={1: 0, 12: 10},
        weight_covered={1: 1.0, 12: 0.999688229},
    )

    rows = metric_rows(
        model="SeasonalNaive",
        reconciler="none",
        fold=fold,
        result=result,
        cfg=cfg,
        device="cpu",
        sha="test-sha",
        weight_window=(633, 660),
    )

    assert rows
    assert {(row["weight_window_start"], row["weight_window_end"]) for row in rows} == {(633, 660)}
    level_12 = next(row for row in rows if row["level"] == 12)
    assert level_12["coverage"] == "200 of 211 (10 excluded, 0.99969 of weight)"


def test_metric_provenance_validator_rejects_legacy_and_mismatched_rows() -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    valid = {
        "fold": "fold_1",
        "train_end": 660,
        "weight_window_start": 633,
        "weight_window_end": 660,
    }
    assert_metric_weight_provenance(cfg, [valid], source="test")

    legacy = {"fold": "fold_1", "train_end": 660}
    with pytest.raises(MetricWeightProvenanceError, match="lacks valid"):
        assert_metric_weight_provenance(cfg, [legacy], source="legacy-run")

    mislabeled = {**valid, "weight_window_start": 661, "weight_window_end": 688}
    with pytest.raises(MetricWeightProvenanceError, match="expected"):
        assert_metric_weight_provenance(cfg, [mislabeled], source="wrong-run")


def test_publish_drops_legacy_rows_instead_of_rewriting_them(tmp_path: Path) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    metrics_path = tmp_path / "reports" / "metrics_sample.jsonl"
    cfg = cfg.model_copy(
        update={"RESULTS": cfg.RESULTS.model_copy(update={"METRICS_FILE": str(metrics_path)})}
    )
    legacy = {
        "model": "LegacyModel",
        "reconciler": "none",
        "fold": "fold_1",
        "level": 1,
        "dataset": cfg.DATA.DATASET,
        "train_end": 660,
    }
    fresh = {
        "model": "FreshModel",
        "reconciler": "none",
        "fold": "fold_1",
        "level": 1,
        "dataset": cfg.DATA.DATASET,
        "train_end": 660,
        "weight_window_start": 633,
        "weight_window_end": 660,
    }
    append_jsonl(metrics_path, [legacy])
    run_dir = tmp_path / "run_1"
    append_jsonl(run_dir / "metrics.jsonl", [fresh])

    _publish(run_dir, cfg)

    assert read_jsonl(metrics_path) == [fresh]


def test_publish_preserves_not_recomputable_reconciliation_rows(tmp_path: Path) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    metrics_path = tmp_path / "reports" / "metrics_sample.jsonl"
    cfg = cfg.model_copy(
        update={"RESULTS": cfg.RESULTS.model_copy(update={"METRICS_FILE": str(metrics_path)})}
    )
    reconciliation = {
        "model": "LegacyReconciled",
        "reconciler": "BottomUp",
        "fold": "fold_1",
        "level": 1,
        "dataset": cfg.DATA.DATASET,
        "train_end": 660,
    }
    fresh = {
        "model": "FreshModel",
        "reconciler": "none",
        "fold": "fold_1",
        "level": 1,
        "dataset": cfg.DATA.DATASET,
        "train_end": 660,
        "weight_window_start": 633,
        "weight_window_end": 660,
    }
    append_jsonl(metrics_path, [reconciliation])
    run_dir = tmp_path / "run_1"
    append_jsonl(run_dir / "metrics.jsonl", [fresh])

    _publish(run_dir, cfg)

    rows = read_jsonl(metrics_path)
    assert {(row["model"], row["reconciler"]) for row in rows} == {
        ("FreshModel", "none"),
        ("LegacyReconciled", "BottomUp"),
    }
    preserved = next(row for row in rows if row["reconciler"] == "BottomUp")
    assert preserved["origin_weight_status"] == "NOT RECOMPUTABLE"


def test_metric_merge_key_keeps_identical_model_rows_from_different_datasets() -> None:
    from backtest.engine import METRIC_KEY, _merge

    common = {
        "model": "Naive",
        "reconciler": "none",
        "fold": "fold_1",
        "level": 12,
    }
    full = {**common, "dataset": "m5-full", "wrmsse": 1.0}
    sample = {**common, "dataset": "m5-sample", "wrmsse": 2.0}

    assert _merge([full], [sample], METRIC_KEY) == [full, sample]
