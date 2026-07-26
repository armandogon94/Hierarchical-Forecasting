"""Saved forecasts are rescored without rebuilding a context for each model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import scripts.rescore_origin_weights as rescorer
from metrics.wrmsse import WrmsseResult
from utils.runs import append_jsonl, read_jsonl


class _FakeContext:
    weight_window = (633, 660)

    def score(self, forecast: np.ndarray) -> WrmsseResult:
        score = float(forecast.mean())
        return WrmsseResult(
            wrmsse=score,
            per_level={1: score, 12: score},
            n_series_scored={1: 1, 12: 1},
            n_series_excluded={1: 0, 12: 0},
            weight_covered={1: 1.0, 12: 1.0},
        )


def _old_row(model: str, level: int) -> dict[str, object]:
    return {
        "model": model,
        "reconciler": "none",
        "fold": "fold_1",
        "is_holdout": False,
        "train_end": 660,
        "horizon": 28,
        "level": level,
        "rmsse": 9.0,
        "wrmsse": 9.0,
        "n_series": 1,
        "n_series_excluded": 0,
        "weight_covered": 1.0,
        "coverage": "full (2)",
        "dataset": "m5-sample",
        "seed": 1337,
        "device": "cpu",
        "git_sha": "forecast-sha",
    }


def test_rescore_builds_one_context_per_fold_and_scores_every_forecast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "run_1"
    (run / "fold_1").mkdir(parents=True)
    for model, value in (("ModelA", 1.0), ("ModelB", 2.0)):
        np.save(
            run / "fold_1" / f"base_{model}.npy",
            np.full((2, 28), value, dtype=np.float32),
        )
    append_jsonl(
        run / "metrics.jsonl",
        [_old_row(model, level) for model in ("ModelA", "ModelB") for level in (1, 12)],
    )
    original_metrics = (run / "metrics.jsonl").read_bytes()

    spec = SimpleNamespace(n_bottom=2, n_series=2)
    matrix = sp.eye(2, format="csr")
    monkeypatch.setattr(rescorer, "build_all", lambda _path: (spec, matrix, None))
    monkeypatch.setattr(
        rescorer,
        "weights_for_cutoff",
        lambda _cfg, _spec, _matrix, _cutoff: np.ones(2),
    )
    context_calls: list[str] = []

    def fake_context(_cfg, _spec, _matrix, _weights, fold):
        context_calls.append(fold.name)
        return _FakeContext()

    monkeypatch.setattr(rescorer, "build_context", fake_context)

    comparisons = rescorer.rescore("cfg/workflow_m5_sample.yaml", [str(run)])

    assert context_calls == ["fold_1"]
    assert {(row.model, row.new_wrmsse) for row in comparisons} == {
        ("ModelA", 1.0),
        ("ModelB", 2.0),
    }
    corrected = read_jsonl(run / "metrics_origin_weights.jsonl")
    assert len(corrected) == 4
    assert {(row["weight_window_start"], row["weight_window_end"]) for row in corrected} == {
        (633, 660)
    }
    assert (run / "metrics.jsonl").read_bytes() == original_metrics


def test_rescore_names_unreadable_forecast_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "runs" / "run_1"
    forecast = run / "fold_1" / "base_ModelA.npy"
    forecast.parent.mkdir(parents=True)
    forecast.write_text("not a NumPy file", encoding="utf-8")
    previous_output = b'{"previous":"complete"}\n'
    (run / "metrics_origin_weights.jsonl").write_bytes(previous_output)
    append_jsonl(run / "metrics.jsonl", [_old_row("ModelA", 1), _old_row("ModelA", 12)])

    spec = SimpleNamespace(n_bottom=2, n_series=2)
    matrix = sp.eye(2, format="csr")
    monkeypatch.setattr(rescorer, "build_all", lambda _path: (spec, matrix, None))
    monkeypatch.setattr(
        rescorer,
        "weights_for_cutoff",
        lambda _cfg, _spec, _matrix, _cutoff: np.ones(2),
    )
    monkeypatch.setattr(
        rescorer,
        "build_context",
        lambda _cfg, _spec, _matrix, _weights, _fold: _FakeContext(),
    )

    with pytest.raises(rescorer.ForecastRescoreError, match=str(forecast)):
        rescorer.rescore("cfg/workflow_m5_sample.yaml", [str(run)])
    assert (run / "metrics_origin_weights.jsonl").read_bytes() == previous_output


@pytest.mark.parametrize(
    "values, reason",
    [
        (np.zeros((2, 28), dtype=np.float64), "required float32"),
        (np.zeros((2, 28), dtype=np.complex64), "required float32"),
        (np.full((2, 28), np.nan, dtype=np.float32), "non-finite"),
        (np.full((2, 28), np.inf, dtype=np.float32), "non-finite"),
    ],
)
def test_load_forecast_rejects_wrong_dtype_and_nonfinite_values(
    tmp_path: Path,
    values: np.ndarray,
    reason: str,
) -> None:
    path = tmp_path / "base_Bad.npy"
    np.save(path, values)

    with pytest.raises(rescorer.ForecastRescoreError, match=reason):
        rescorer._load_forecast(path, n_bottom=2, horizon=28)


def test_rescore_rejects_run_fold_provenance_mismatch(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run_1"
    path = run / "fold_1" / "base_ModelA.npy"
    path.parent.mkdir(parents=True)
    np.save(path, np.zeros((2, 28), dtype=np.float32))
    rows = [_old_row("ModelA", level) for level in (1, 12)]
    for row in rows:
        row["horizon"] = 27
    append_jsonl(run / "metrics.jsonl", rows)

    with pytest.raises(rescorer.ForecastArtifactMismatchError, match="expected"):
        rescorer.rescore("cfg/workflow_m5_sample.yaml", [str(run)])


def test_rescore_rejects_missing_published_forecast(tmp_path: Path) -> None:
    run = tmp_path / "run_1"
    append_jsonl(run / "metrics.jsonl", [_old_row("ModelA", 1), _old_row("ModelA", 12)])

    with pytest.raises(rescorer.ForecastArtifactMismatchError, match="missing"):
        rescorer.rescore("cfg/workflow_m5_sample.yaml", [str(run)])


def test_rescore_rejects_forecast_under_unconfigured_fold(tmp_path: Path) -> None:
    run = tmp_path / "run_1"
    forecast = run / "unexpected_fold" / "base_ModelA.npy"
    forecast.parent.mkdir(parents=True)
    np.save(forecast, np.zeros((2, 28), dtype=np.float32))
    append_jsonl(run / "metrics.jsonl", [_old_row("ModelA", 1), _old_row("ModelA", 12)])

    with pytest.raises(
        rescorer.ForecastArtifactMismatchError,
        match=str(forecast),
    ):
        rescorer.rescore("cfg/workflow_m5_sample.yaml", [str(run)])
