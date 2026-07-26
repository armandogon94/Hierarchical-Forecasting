"""Bulk publishing must be dataset-safe and lossless for reconciliation evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from cfg.schema import load_workflow
from scripts.publish_metrics import BaseMetricTruncationError, PublicationInputError, publish
from utils.runs import append_jsonl, read_jsonl


def _metric_row(
    *,
    reconciler: str,
    wrmsse: float,
    weight_window: bool,
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": "Naive",
        "reconciler": reconciler,
        "fold": "fold_1",
        "is_holdout": False,
        "train_end": 660,
        "horizon": 28,
        "level": 12,
        "rmsse": wrmsse,
        "wrmsse": wrmsse,
        "n_series": 200,
        "n_series_excluded": 10,
        "weight_covered": 0.999688229,
        "coverage": "full (434)",
        "dataset": "m5-sample",
        "seed": 1337,
        "device": "cpu",
        "git_sha": "forecast-sha",
    }
    if weight_window:
        row["weight_window_start"] = 633
        row["weight_window_end"] = 660
    return row


def test_publish_prefers_corrected_rows_and_preserves_reconciliation(
    tmp_path: Path,
) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    report = tmp_path / "reports" / "metrics_sample.jsonl"
    cfg = cfg.model_copy(
        update={"RESULTS": cfg.RESULTS.model_copy(update={"METRICS_FILE": str(report)})}
    )

    reconciliation = _metric_row(reconciler="BottomUp", wrmsse=1.5, weight_window=False)
    append_jsonl(report, [reconciliation])

    run = tmp_path / "runs" / "run_1"
    append_jsonl(
        run / "metrics.jsonl",
        [_metric_row(reconciler="none", wrmsse=9.0, weight_window=False)],
    )
    corrected = _metric_row(reconciler="none", wrmsse=1.25, weight_window=True)
    append_jsonl(run / "metrics_origin_weights.jsonl", [corrected])

    metric_count, _compute_count = publish(cfg, [run])

    rows = read_jsonl(report)
    assert metric_count == 2
    assert {(row["reconciler"], row["wrmsse"]) for row in rows} == {
        ("BottomUp", 1.5),
        ("none", 1.25),
    }
    assert all(row["coverage"] == "200 of 420 (10 excluded, 0.99969 of weight)" for row in rows)
    preserved = next(row for row in rows if row["reconciler"] == "BottomUp")
    assert preserved["origin_weight_status"] == "NOT RECOMPUTABLE"
    assert "saved reconciled forecast unavailable" in preserved["origin_weight_status_reason"]


def test_publish_refuses_zero_runs(tmp_path: Path) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    report = tmp_path / "metrics_sample.jsonl"
    cfg = cfg.model_copy(
        update={"RESULTS": cfg.RESULTS.model_copy(update={"METRICS_FILE": str(report)})}
    )

    with pytest.raises(PublicationInputError, match="zero runs"):
        publish(cfg, [])


def test_publish_refuses_partial_corrected_run_without_touching_report(
    tmp_path: Path,
) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    report = tmp_path / "metrics_sample.jsonl"
    cfg = cfg.model_copy(
        update={"RESULTS": cfg.RESULTS.model_copy(update={"METRICS_FILE": str(report)})}
    )
    original = _metric_row(reconciler="BottomUp", wrmsse=1.5, weight_window=False)
    append_jsonl(report, [original])
    original_bytes = report.read_bytes()

    run = tmp_path / "run_1"
    model_a = _metric_row(reconciler="none", wrmsse=1.0, weight_window=False)
    model_b = {**model_a, "model": "SeasonalNaive(7)"}
    append_jsonl(run / "metrics.jsonl", [model_a, model_b])
    corrected_a = _metric_row(reconciler="none", wrmsse=1.1, weight_window=True)
    append_jsonl(run / "metrics_origin_weights.jsonl", [corrected_a])

    with pytest.raises(BaseMetricTruncationError, match="corrected base keys"):
        publish(cfg, [run])

    assert report.read_bytes() == original_bytes
