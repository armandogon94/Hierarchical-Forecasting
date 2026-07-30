"""Focused behavior tests for the reconciliation stage runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import hierarchy.aggregate
import reconciliation.run as reconciliation_run
from cfg.schema import WorkflowConfig, load_workflow
from datasets.folds import Fold
from hierarchy.spec import build_spec
from hierarchy.summing_matrix import build_s
from metrics.wrmsse import WrmsseResult
from reconciliation.coherence import CoherenceReport
from reconciliation.methods import ReconcileOutcome
from utils.runs import read_jsonl, report_companion_path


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


def _sample_config(tmp_path: Path) -> WorkflowConfig:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    return cfg.model_copy(
        update={
            "DATA": cfg.DATA.model_copy(update={"PROCESSED_DIR": str(tmp_path / "processed")}),
            "RESULTS": cfg.RESULTS.model_copy(
                update={
                    "RUNS_DIR": str(tmp_path / "runs"),
                    "REPORTS_DIR": str(tmp_path / "reports"),
                    "METRICS_FILE": str(tmp_path / "reports" / "metrics_sample.jsonl"),
                }
            ),
        }
    )


def _write_run_meta(run_dir: Path, dataset: str) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps({"config": {"DATA": {"DATASET": dataset}}}),
        encoding="utf-8",
    )


def test_filter_methods_preserves_config_order_and_rejects_unknown_names() -> None:
    configured = ["BottomUp", "MinTrace-ols", "MinTrace-wls_struct", "MinTrace-wls_var"]

    assert reconciliation_run.filter_methods(
        configured,
        {"MinTrace-wls_struct", "BottomUp"},
    ) == ["BottomUp", "MinTrace-wls_struct"]

    with pytest.raises(ValueError, match="unknown reconciliation methods"):
        reconciliation_run.filter_methods(configured, {"NotAReconciler"})


def test_run_dataset_handles_missing_malformed_and_valid_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()

    assert reconciliation_run.run_dataset(run_dir) is None

    meta = run_dir / "run_meta.json"
    meta.write_text("{", encoding="utf-8")
    assert reconciliation_run.run_dataset(run_dir) is None

    meta.write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert reconciliation_run.run_dataset(run_dir) is None

    meta.write_text(
        json.dumps({"config": {"DATA": {"DATASET": "m5-sample"}}}),
        encoding="utf-8",
    )
    assert reconciliation_run.run_dataset(run_dir) == "m5-sample"


def test_matching_runs_sorts_implicit_matches_and_guards_explicit_mismatch(
    tmp_path: Path,
) -> None:
    cfg = _sample_config(tmp_path)
    runs_dir = Path(cfg.RESULTS.RUNS_DIR)
    run_10 = runs_dir / "run_10"
    run_2 = runs_dir / "run_2"
    run_1 = runs_dir / "run_1"
    _write_run_meta(run_10, cfg.DATA.DATASET)
    _write_run_meta(run_2, cfg.DATA.DATASET)
    _write_run_meta(run_1, "m5-full")

    assert reconciliation_run.matching_runs(cfg, None) == [run_2, run_10]

    no_metadata = runs_dir / "manual"
    no_metadata.mkdir()
    assert reconciliation_run.matching_runs(cfg, [str(no_metadata)]) == [no_metadata]

    with pytest.raises(
        reconciliation_run.DatasetMismatchError,
        match="Reconciling across datasets is meaningless",
    ):
        reconciliation_run.matching_runs(cfg, [str(run_1)])


def test_base_forecast_files_uses_the_newest_copy(tmp_path: Path) -> None:
    fold = Fold(name="fold_1", train_end=660, horizon=28)
    older = tmp_path / "run_1" / fold.name
    newer = tmp_path / "run_2" / fold.name
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    np.save(older / "base_ModelA.npy", np.zeros((1, 1)))
    np.save(older / "base_ModelB.npy", np.zeros((1, 1)))
    np.save(newer / "base_ModelA.npy", np.ones((1, 1)))

    files = reconciliation_run.base_forecast_files(
        [older.parent, newer.parent],
        fold,
    )

    assert files == {
        "ModelA": newer / "base_ModelA.npy",
        "ModelB": older / "base_ModelB.npy",
    }


def test_residual_sample_uses_preceding_fold_forecast_and_actuals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _sample_config(tmp_path)
    previous = Fold(name="fold_1", train_end=3, horizon=2)
    forecast_path = tmp_path / "base_Model.npy"
    bottom_forecast = np.arange(4, dtype=np.float32).reshape(2, 2)
    np.save(forecast_path, bottom_forecast)
    s = sp.csr_matrix(np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64))
    bottom_actuals = np.ones((2, 2), dtype=np.int32)

    monkeypatch.setattr(
        reconciliation_run,
        "base_forecast_files",
        lambda _run_dirs, _fold: {"Model": forecast_path},
    )
    monkeypatch.setattr(
        hierarchy.aggregate,
        "actuals_panel",
        lambda _cfg, _spec, start, end: bottom_actuals,
    )

    assert reconciliation_run.residual_sample(cfg, object(), s, [], None, "Model") is None
    residuals = reconciliation_run.residual_sample(cfg, object(), s, [], previous, "Model")

    assert residuals is not None
    np.testing.assert_array_equal(
        residuals["y_hat_insample"],
        s @ bottom_forecast.astype(np.float64),
    )
    np.testing.assert_array_equal(
        residuals["y_insample"],
        s @ bottom_actuals,
    )


def test_residual_sample_returns_none_when_forecast_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _sample_config(tmp_path)
    previous = Fold(name="fold_1", train_end=3, horizon=2)

    monkeypatch.setattr(
        reconciliation_run,
        "base_forecast_files",
        lambda _run_dirs, _fold: {"Model": tmp_path / "missing.npy"},
    )

    assert (
        reconciliation_run.residual_sample(
            cfg, object(), sp.csr_matrix((1, 1)), [], previous, "Model"
        )
        is None
    )


def test_reconcile_fold_filters_models_and_records_residual_dependent_skips(
    tiny_items,
    tiny_hierarchy_file,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _sample_config(tmp_path)
    cfg = cfg.model_copy(
        update={
            "RECONCILIATION": cfg.RECONCILIATION.model_copy(
                update={
                    "METHODS": [
                        "BottomUp",
                        "MinTrace-wls_var",
                        "TopDown",
                        "MiddleOut",
                    ]
                }
            )
        }
    )
    resolved_spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(resolved_spec, tiny_items)
    fold = Fold(name="fold_1", train_end=660, horizon=28)
    chosen_path = tmp_path / "base_Chosen.npy"
    other_path = tmp_path / "base_Other.npy"
    np.save(chosen_path, np.zeros((resolved_spec.n_bottom, fold.horizon)))
    np.save(other_path, np.ones((resolved_spec.n_bottom, fold.horizon)))
    calls: list[str] = []

    monkeypatch.setattr(
        reconciliation_run,
        "base_forecast_files",
        lambda _run_dirs, _fold: {"Chosen": chosen_path, "Other": other_path},
    )
    monkeypatch.setattr(
        reconciliation_run,
        "residual_sample",
        lambda *_args: None,
    )

    def fake_run_reconciler(
        name,
        _spec,
        _s,
        _base_all,
        _residuals,
        _atol,
        _memory_ceiling_gb,
    ) -> ReconcileOutcome:
        calls.append(name)
        return ReconcileOutcome(
            name=name,
            scope="not run",
            forecasts=None,
            solve_s=0.0,
            peak_rss_gb=0.0,
            coherence=CoherenceReport(
                max_abs_violation=0.0,
                atol=cfg.RECONCILIATION.COHERENCE_ATOL,
                n_series=resolved_spec.n_series,
                passed=True,
            ),
            note="controlled skip",
        )

    monkeypatch.setattr(reconciliation_run, "run_reconciler", fake_run_reconciler)

    metrics, table = reconciliation_run.reconcile_fold(
        cfg,
        resolved_spec,
        s,
        _FakeScoringContext(),
        [],
        fold,
        None,
        "test-sha",
        only_models={"Chosen"},
        shrink_model="Chosen",
    )

    assert metrics == []
    assert calls == ["BottomUp"]
    assert [row["reconciler"] for row in table] == [
        "BottomUp",
        "MinTrace-wls_var",
        "TopDown",
        "MiddleOut",
        "MinTrace-mint_shrink",
    ]
    assert all(row["model"] == "Chosen" for row in table)
    assert table[0]["coherence"] == 0.0
    assert table[0]["wrmsse"] is None
    assert all(row["scope"] == "no residual source" for row in table[1:])


def test_main_returns_one_when_no_matching_run_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _sample_config(tmp_path)
    monkeypatch.setattr(reconciliation_run, "configure_logging", lambda: None)
    monkeypatch.setattr(reconciliation_run, "load_workflow", lambda _path: cfg)
    monkeypatch.setattr(reconciliation_run, "git_sha", lambda: "test-sha")
    monkeypatch.setattr(reconciliation_run, "build_all", lambda _path: (object(), object(), None))
    monkeypatch.setattr(reconciliation_run, "matching_runs", lambda _cfg, _runs: [])

    assert reconciliation_run.main(["--config", "test.yaml"]) == 1


def test_main_filters_folds_and_writes_metrics_and_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _sample_config(tmp_path)
    folds = [
        Fold(name="fold_skip", train_end=10, horizon=2),
        Fold(name="fold_empty", train_end=12, horizon=2),
        Fold(name="fold_run", train_end=14, horizon=2),
    ]
    run_dirs = [tmp_path / "run_a", tmp_path / "run_b"]
    forecast_path = tmp_path / "base_ModelA.npy"
    np.save(forecast_path, np.zeros((1, 1)))
    captured: dict[str, object] = {}

    class _Origin:
        def folds(self) -> list[Fold]:
            return folds

    def fake_matching_runs(_cfg, explicit):
        captured["explicit"] = explicit
        return run_dirs

    def fake_base_files(_run_dirs, fold):
        if fold.name == "fold_run":
            return {"ModelA": forecast_path}
        return {}

    def fake_save_weights(path, _spec, _weights):
        captured["weight_path"] = path

    def fake_reconcile_fold(
        _cfg,
        _spec,
        _s,
        _ctx,
        _run_dirs,
        fold,
        previous,
        sha,
        only_models=None,
        only_methods=None,
        shrink_model="",
    ):
        captured["reconcile_args"] = (
            fold,
            previous,
            sha,
            only_models,
            only_methods,
            shrink_model,
        )
        metric = {
            "dataset": cfg.DATA.DATASET,
            "model": "ModelA",
            "reconciler": "BottomUp",
            "fold": fold.name,
            "level": 1,
        }
        table = [
            {
                "model": "ModelA",
                "reconciler": "BottomUp",
                "fold": fold.name,
                "wrmsse": 0.75,
                "delta_vs_base": 0.0,
                "scope": "full",
            },
            {
                "model": "ModelB",
                "reconciler": "TopDown",
                "fold": fold.name,
                "wrmsse": None,
                "delta_vs_base": None,
                "scope": "not run",
            },
        ]
        return [metric], table

    monkeypatch.setattr(reconciliation_run, "configure_logging", lambda: None)
    monkeypatch.setattr(reconciliation_run, "load_workflow", lambda _path: cfg)
    monkeypatch.setattr(reconciliation_run, "git_sha", lambda: "test-sha")
    monkeypatch.setattr(reconciliation_run, "build_all", lambda _path: (object(), object(), None))
    monkeypatch.setattr(reconciliation_run, "matching_runs", fake_matching_runs)
    monkeypatch.setattr(
        reconciliation_run.RollingOrigin,
        "from_config",
        classmethod(lambda _cls, _cfg: _Origin()),
    )
    monkeypatch.setattr(reconciliation_run, "base_forecast_files", fake_base_files)
    monkeypatch.setattr(reconciliation_run, "weights_for_cutoff", lambda *_args: np.ones(1))
    monkeypatch.setattr(reconciliation_run, "save_weights", fake_save_weights)
    monkeypatch.setattr(reconciliation_run, "build_context", lambda *_args: object())
    monkeypatch.setattr(reconciliation_run, "reconcile_fold", fake_reconcile_fold)

    exit_code = reconciliation_run.main(
        [
            "--config",
            "test.yaml",
            "--run",
            str(run_dirs[0]),
            "--run",
            str(run_dirs[1]),
            "--folds",
            "fold_empty,fold_run",
            "--models",
            "ModelA,ModelB",
            "--shrink-model",
            "ModelA",
        ]
    )

    assert exit_code == 0
    assert captured["explicit"] == [str(path) for path in run_dirs]
    assert captured["weight_path"] == Path(cfg.DATA.PROCESSED_DIR) / "weights_d14.parquet"
    assert captured["reconcile_args"] == (
        folds[2],
        folds[1],
        "test-sha",
        {"ModelA", "ModelB"},
        None,
        "ModelA",
    )
    assert read_jsonl(cfg.RESULTS.METRICS_FILE) == [
        {
            "dataset": cfg.DATA.DATASET,
            "fold": "fold_run",
            "level": 1,
            "model": "ModelA",
            "reconciler": "BottomUp",
        }
    ]
    reconciliation_path = report_companion_path(
        cfg.RESULTS.METRICS_FILE,
        "reconciliation",
    )
    assert len(read_jsonl(reconciliation_path)) == 2
    output = capsys.readouterr().out
    assert "0.7500" in output
    assert "not run" in output
