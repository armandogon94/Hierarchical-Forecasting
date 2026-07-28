"""Focused tests for reconciliation method dispatch and guarded execution."""

from __future__ import annotations

import importlib
from functools import partial
from typing import Any, ClassVar

import numpy as np
import pytest

import reconciliation.methods as reconciliation_methods
import utils.resources as resources
from hierarchy.spec import build_spec
from hierarchy.summing_matrix import build_s
from reconciliation.methods import (
    ReconcileOutcome,
    UnknownReconcilerError,
    build_tags,
    make_reconciler,
    mint_shrink_covariance_gb,
    run_reconciler,
)


class _RecordingMethod:
    """Record constructor and fit arguments while returning the supplied forecast."""

    created: ClassVar[list[_RecordingMethod]] = []

    def __init__(self, kind: str, **kwargs: Any) -> None:
        self.kind = kind
        self.init_kwargs = kwargs
        self.fit_kwargs: dict[str, Any] = {}
        self.created.append(self)

    def fit_predict(self, **kwargs: Any) -> dict[str, np.ndarray]:
        self.fit_kwargs = kwargs
        return {"mean": kwargs["y_hat"]}


@pytest.fixture
def method_spies(monkeypatch) -> list[_RecordingMethod]:
    """Replace third-party reconcilers with argument-recording stand-ins."""
    hf_methods = importlib.import_module("hierarchicalforecast.methods")
    _RecordingMethod.created = []
    monkeypatch.setattr(hf_methods, "BottomUpSparse", partial(_RecordingMethod, "bottom_up_sparse"))
    monkeypatch.setattr(hf_methods, "MinTraceSparse", partial(_RecordingMethod, "min_trace_sparse"))
    monkeypatch.setattr(hf_methods, "MinTrace", partial(_RecordingMethod, "min_trace"))
    monkeypatch.setattr(hf_methods, "TopDown", partial(_RecordingMethod, "top_down"))
    monkeypatch.setattr(hf_methods, "MiddleOut", partial(_RecordingMethod, "middle_out"))
    return _RecordingMethod.created


@pytest.mark.parametrize(
    ("requested", "label", "kind", "method_kwargs", "needs_history", "needs_tags"),
    [
        ("BottomUp", "BottomUp", "bottom_up_sparse", {}, False, False),
        ("MinTrace-ols", "MinT(ols)", "min_trace_sparse", {"method": "ols"}, False, False),
        (
            "MinTrace-wls_struct",
            "MinT(wls_struct)",
            "min_trace_sparse",
            {"method": "wls_struct"},
            False,
            False,
        ),
        (
            "MinTrace-wls_var",
            "MinT(wls_var)",
            "min_trace_sparse",
            {"method": "wls_var"},
            True,
            False,
        ),
        (
            "MinTrace-mint_shrink",
            "MinT(shrink)",
            "min_trace",
            {"method": "mint_shrink"},
            True,
            False,
        ),
        (
            "TopDown",
            "TopDown(fp)",
            "top_down",
            {"method": "forecast_proportions"},
            True,
            True,
        ),
        (
            "MiddleOut",
            "MiddleOut",
            "middle_out",
            {
                "middle_level": "Level9",
                "top_down_method": "forecast_proportions",
            },
            True,
            True,
        ),
    ],
)
def test_factory_dispatches_and_adapter_passes_required_arguments(
    requested,
    label,
    kind,
    method_kwargs,
    needs_history,
    needs_tags,
    tiny_items,
    tiny_hierarchy_file,
    method_spies,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    base = np.arange(spec.n_series, dtype=np.float64).reshape(spec.n_series, 1)
    residuals = {
        "y_insample": np.ones_like(base),
        "y_hat_insample": np.zeros_like(base),
    }

    reconciler = make_reconciler(requested, spec, s)
    result = reconciler.reconcile(base, residuals if needs_history else None)

    assert reconciler.name == label
    np.testing.assert_array_equal(result, base)
    method = method_spies[-1]
    assert method.kind == kind
    assert method.init_kwargs == method_kwargs
    assert method.fit_kwargs["S"].dtype == np.float64
    np.testing.assert_array_equal(method.fit_kwargs["y_hat"], base)
    assert ("y_insample" in method.fit_kwargs) is needs_history
    assert ("y_hat_insample" in method.fit_kwargs) is needs_history
    assert ("tags" in method.fit_kwargs) is needs_tags
    if needs_tags:
        assert method.fit_kwargs["tags"].keys() == build_tags(spec).keys()


def test_adapter_requires_history_for_history_based_method(
    tiny_items,
    tiny_hierarchy_file,
    method_spies,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    reconciler = make_reconciler("TopDown", spec, s)

    with pytest.raises(ValueError, match="requires in-sample residuals"):
        reconciler.reconcile(np.zeros((spec.n_series, 1), dtype=np.float64))

    assert method_spies[-1].kind == "top_down"


def test_factory_rejects_unknown_name(tiny_items, tiny_hierarchy_file, method_spies) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)

    with pytest.raises(UnknownReconcilerError, match="available"):
        make_reconciler("unknown", spec, s)

    assert method_spies == []


def test_covariance_size_and_tags_are_derived_from_inputs(
    tiny_items,
    tiny_hierarchy_file,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)

    expected_gb = spec.n_series * spec.n_series * np.dtype(np.float64).itemsize / 1024**3
    assert mint_shrink_covariance_gb(spec.n_series) == expected_gb
    tags = build_tags(spec)
    assert tuple(tags) == tuple(f"Level{level.level}" for level in spec.levels)
    for level in spec.levels:
        np.testing.assert_array_equal(
            tags[f"Level{level.level}"],
            np.arange(spec.level_slice(level.level).start, spec.level_slice(level.level).stop),
        )


class _Monitor:
    """Deterministic stand-in for the process resource sampler."""

    def __init__(self, ceiling_gb: float) -> None:
        self.peak_rss_gb = ceiling_gb

    def __enter__(self) -> _Monitor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _Reconciler:
    """Configurable reconciler stand-in for guarded execution tests."""

    def __init__(self, forecast: np.ndarray | None = None, error: Exception | None = None) -> None:
        self.name = "test reconciler"
        self.forecast = forecast
        self.error = error

    def reconcile(
        self,
        _base_all: np.ndarray,
        _residuals: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        if self.error is not None:
            raise self.error
        assert self.forecast is not None
        return self.forecast


def test_run_reconciler_refuses_shrink_above_memory_ceiling(
    tiny_items,
    tiny_hierarchy_file,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)

    outcome = run_reconciler(
        "MinTrace-mint_shrink",
        spec,
        s,
        np.zeros((spec.n_series, 1), dtype=np.float64),
        None,
        atol=np.finfo(np.float64).eps,
        memory_ceiling_gb=0.0,
    )

    assert not outcome.ran
    assert outcome.name == "MinT(shrink)"
    assert outcome.scope == "OOM - not run"
    assert outcome.coherence is None
    assert str(spec.n_series) in outcome.note.replace(",", "")


def test_run_reconciler_records_memory_guard_failure(
    tiny_items,
    tiny_hierarchy_file,
    monkeypatch,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    ceiling = resources.MEMORY_CEILING_GB
    reconciler = _Reconciler(error=resources.MemoryCeilingExceededError("memory guard"))
    monkeypatch.setattr(reconciliation_methods, "make_reconciler", lambda *_args: reconciler)
    monkeypatch.setattr(resources, "ResourceMonitor", _Monitor)

    outcome = run_reconciler(
        "BottomUp",
        spec,
        s,
        np.zeros((spec.n_series, 1), dtype=np.float64),
        None,
        atol=np.finfo(np.float64).eps,
        memory_ceiling_gb=ceiling,
    )

    assert not outcome.ran
    assert outcome.scope == "OOM - not run"
    assert outcome.peak_rss_gb == ceiling
    assert outcome.note == "memory guard"


def test_run_reconciler_records_library_refusal(
    tiny_items,
    tiny_hierarchy_file,
    monkeypatch,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    reconciler = _Reconciler(error=ValueError("not applicable to this structure"))
    monkeypatch.setattr(reconciliation_methods, "make_reconciler", lambda *_args: reconciler)
    monkeypatch.setattr(resources, "ResourceMonitor", _Monitor)

    outcome = run_reconciler(
        "TopDown",
        spec,
        s,
        np.zeros((spec.n_series, 1), dtype=np.float64),
        None,
        atol=np.finfo(np.float64).eps,
        memory_ceiling_gb=resources.MEMORY_CEILING_GB,
    )

    assert not outcome.ran
    assert outcome.scope == "not applicable"
    assert outcome.note == "ValueError: not applicable to this structure"
    assert outcome.solve_s >= 0.0


def test_run_reconciler_returns_forecast_and_coherence_report(
    tiny_items,
    tiny_hierarchy_file,
    monkeypatch,
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    bottom = np.arange(spec.n_bottom, dtype=np.float64).reshape(spec.n_bottom, 1)
    coherent = np.asarray(s.astype(np.float64) @ bottom)
    reconciler = _Reconciler(forecast=coherent)
    monkeypatch.setattr(reconciliation_methods, "make_reconciler", lambda *_args: reconciler)
    monkeypatch.setattr(resources, "ResourceMonitor", _Monitor)

    outcome = run_reconciler(
        "BottomUp",
        spec,
        s,
        coherent,
        None,
        atol=np.finfo(np.float64).eps,
        memory_ceiling_gb=resources.MEMORY_CEILING_GB,
    )

    assert outcome.ran
    np.testing.assert_array_equal(outcome.forecasts, coherent)
    assert outcome.scope == f"full ({spec.n_series:,})"
    assert outcome.peak_rss_gb == resources.MEMORY_CEILING_GB
    assert outcome.coherence is not None
    assert outcome.coherence.passed
    assert outcome.solve_s >= 0.0


def test_reconcile_outcome_ran_tracks_forecast_presence() -> None:
    without_forecast = ReconcileOutcome(
        name="test",
        scope="not run",
        forecasts=None,
        solve_s=0.0,
        peak_rss_gb=0.0,
        coherence=None,
    )
    with_forecast = ReconcileOutcome(
        name="test",
        scope="full",
        forecasts=np.empty((0, 0), dtype=np.float64),
        solve_s=0.0,
        peak_rss_gb=0.0,
        coherence=None,
    )

    assert not without_forecast.ran
    assert with_forecast.ran
