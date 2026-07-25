"""Reconciliation output must preserve the fold-local weight provenance."""

from __future__ import annotations

import numpy as np

import reconciliation.run as reconciliation_run
from cfg.schema import load_workflow
from datasets.folds import Fold
from hierarchy.spec import build_spec
from hierarchy.summing_matrix import build_s
from metrics.wrmsse import WrmsseResult
from reconciliation.methods import ReconcileOutcome


class _FakeScoringContext:
    weight_window = (633, 660)

    def __init__(self) -> None:
        self.result = WrmsseResult(
            wrmsse=1.25,
            per_level={1: 1.0, 12: 1.5},
            n_series_scored={1: 1, 12: 24},
            n_series_excluded={1: 0, 12: 0},
            weight_covered={1: 1.0, 12: 1.0},
        )

    def score(self, _forecasts: np.ndarray) -> WrmsseResult:
        return self.result


def test_reconciliation_metric_and_table_rows_record_weight_window(
    tiny_items,
    tiny_hierarchy_file,
    tmp_path,
    monkeypatch,
) -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    cfg = cfg.model_copy(
        update={"RECONCILIATION": cfg.RECONCILIATION.model_copy(update={"METHODS": ["BottomUp"]})}
    )
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    fold = Fold(name="fold_1", train_end=660, horizon=28)
    forecast_path = tmp_path / "base_TestModel.npy"
    np.save(forecast_path, np.zeros((spec.n_bottom, fold.horizon), dtype=np.float64))

    monkeypatch.setattr(
        reconciliation_run,
        "base_forecast_files",
        lambda _run_dirs, _fold: {"TestModel": forecast_path},
    )

    def fake_run_reconciler(
        name,
        _spec,
        _s,
        base_all,
        _residuals,
        _atol,
        _memory_ceiling_gb,
    ) -> ReconcileOutcome:
        return ReconcileOutcome(
            name=name,
            scope=f"full ({spec.n_series})",
            forecasts=base_all,
            solve_s=0.0,
            peak_rss_gb=0.0,
            coherence=None,
        )

    monkeypatch.setattr(reconciliation_run, "run_reconciler", fake_run_reconciler)
    metrics, table = reconciliation_run.reconcile_fold(
        cfg,
        spec,
        s,
        _FakeScoringContext(),
        [],
        fold,
        None,
        "test-sha",
    )

    assert metrics
    assert table
    for row in [*metrics, *table]:
        assert row["weight_window_start"] == 633
        assert row["weight_window_end"] == 660
