"""Every registered model satisfies the Protocol, and an unknown name RAISES.

Models that declare :class:`ContextBoundForecaster` are bound to a REAL feature context
built from the committed synthetic fixture (``data/synthetic/``) before ``fit`` -- the
same thing ``backtest/engine.py`` does. Without that, the two LightGBM rows were the
only models in the registry this suite never actually fitted, so the determinism
guarantee below covered every model except the one it matters most for.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from models.protocols import ContextBoundForecaster, Forecaster
from models.registry import UnknownModelError, available, create_model, load_all_models

load_all_models()  # populate the registry before parametrize() reads available()

N_SERIES, N_DAYS, HORIZON = 24, 120, 28
SYNTHETIC_CONFIG = "cfg/workflow_synthetic.yaml"


@pytest.fixture(scope="module", autouse=True)
def use_one_statsforecast_worker_when_process_pools_are_denied() -> Iterator[None]:
    """Keep model assertions runnable where macOS semaphore queries are denied."""
    try:
        os.sysconf("SC_SEM_NSEMS_MAX")
    except PermissionError:
        from models.baselines import _StatsForecastAdapter

        original_n_jobs = _StatsForecastAdapter._n_jobs
        _StatsForecastAdapter._n_jobs = 1
        try:
            yield
        finally:
            _StatsForecastAdapter._n_jobs = original_n_jobs
    else:
        yield


@pytest.fixture
def panel() -> np.ndarray:
    rng = np.random.default_rng(1337)
    return rng.poisson(1.0, size=(N_SERIES, N_DAYS)).astype(np.int32)


@pytest.fixture(scope="module")
def feature_context() -> tuple[Any, np.ndarray]:
    """An engine-shaped ``(FeatureContext, panel)`` from the committed synthetic fixture.

    A 24 x 120 random panel cannot exercise a feature-based model: ``features/build.py``
    needs the calendar, the price matrix and the item hierarchy, and its training origins
    step back ``cutoff - horizon - k * stride`` so a 120-day panel has no usable origin at
    all. ``data/synthetic/`` is 200 series x 800 days, seeded, generated from no external
    dataset and committed, so this runs offline, in CI and in a fresh clone.
    """
    from backtest.engine import FeatureContext
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items, train_panel
    from hierarchy.spec import build_spec

    cfg = load_workflow(SYNTHETIC_CONFIG)
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    cutoff = cfg.DATA.N_TRAIN_DAYS
    ctx = FeatureContext(
        cfg=cfg,
        items=items,
        bottom_ids=spec.bottom_ids,
        horizon=cfg.BACKTEST.HORIZON,
        n_origins=cfg.FEATURES.N_ORIGINS,
        origin_stride=cfg.FEATURES.ORIGIN_STRIDE,
    )
    return ctx, train_panel(cfg, spec, cutoff)


def fit_ready(
    name: str,
    panel: np.ndarray,
    feature_context: tuple[Any, np.ndarray],
    seed: int = 1337,
) -> tuple[Any, np.ndarray]:
    """A model plus the panel it can legitimately be fitted on.

    Binding is driven by the Protocol, not by the model's name, so a new
    context-bound model is covered by every test below the moment it is registered.
    """
    model = create_model(name, hp={}, seed=seed)
    if isinstance(model, ContextBoundForecaster):
        ctx, real_panel = feature_context
        model.bind_context(ctx)
        return model, real_panel
    return model, panel


def test_the_registry_is_not_empty() -> None:
    assert available()


def test_at_least_one_model_declares_the_context_bound_protocol() -> None:
    """Guards the guard: if nothing is context-bound, `fit_ready` silently does nothing."""
    bound = [n for n in available() if isinstance(create_model(n), ContextBoundForecaster)]
    assert bound == ["LightGBM-Tweedie-direct", "LightGBM-Tweedie-recursive"], bound


@pytest.mark.parametrize("name", available())
def test_every_registered_model_conforms(
    name: str, panel: np.ndarray, feature_context: tuple[Any, np.ndarray]
) -> None:
    model, y = fit_ready(name, panel, feature_context)
    assert isinstance(model, Forecaster)
    assert isinstance(model.name, str) and model.name
    assert model.device in {"cpu", "mps"}

    model.fit(y, cutoff=y.shape[1])
    out = model.predict(HORIZON)
    assert out.shape == (y.shape[0], HORIZON)
    assert out.dtype == np.float64
    assert np.isfinite(out).all(), f"{name} produced non-finite forecasts"


@pytest.mark.parametrize("name", available())
def test_forecasts_are_non_negative(
    name: str, panel: np.ndarray, feature_context: tuple[Any, np.ndarray]
) -> None:
    """Unit sales cannot be negative; a model that emits negatives has a bug."""
    model, y = fit_ready(name, panel, feature_context)
    model.fit(y, cutoff=y.shape[1])
    assert (model.predict(HORIZON) >= 0).all()


@pytest.mark.parametrize("name", available())
def test_same_seed_same_forecast(
    name: str, panel: np.ndarray, feature_context: tuple[Any, np.ndarray]
) -> None:
    """Determinism at the model level: identical inputs and seed -> identical output."""
    a, y = fit_ready(name, panel, feature_context)
    b, _ = fit_ready(name, panel, feature_context)
    a.fit(y, cutoff=y.shape[1])
    b.fit(y, cutoff=y.shape[1])
    assert np.array_equal(a.predict(HORIZON), b.predict(HORIZON))


@pytest.mark.parametrize(
    "name", [n for n in available() if isinstance(create_model(n), ContextBoundForecaster)]
)
def test_context_bound_models_refuse_to_fit_unbound(name: str, panel: np.ndarray) -> None:
    """The precondition is the point: fitting without a context must RAISE, not guess.

    A model that quietly fitted on whatever it could reach would be a model that can
    read past its cutoff, so this failure mode is load-bearing and stays tested.
    """
    with pytest.raises(RuntimeError, match="bind_context"):
        create_model(name, hp={}, seed=1337).fit(panel, cutoff=N_DAYS)


def test_unknown_name_raises_keyerror_listing_what_exists() -> None:
    """Never returns None: a None model becomes a nan row that someone later deletes."""
    with pytest.raises(UnknownModelError) as exc:
        create_model("LSTM-with-attention-and-vibes")
    assert "available" in str(exc.value)
    for name in available():
        assert name in str(exc.value)


def test_unknown_name_is_catchable_as_plain_keyerror() -> None:
    with pytest.raises(KeyError):
        create_model("nope")


def test_predict_before_fit_raises(panel: np.ndarray) -> None:
    from models.baselines import NotFittedError

    with pytest.raises(NotFittedError):
        create_model("SeasonalNaive").predict(HORIZON)


def test_seasonal_naive_actually_repeats_the_last_cycle(panel: np.ndarray) -> None:
    """A behavioural test, not just a shape test."""
    model = create_model("SeasonalNaive", hp={"season_length": 7})
    model.fit(panel, cutoff=N_DAYS)
    out = model.predict(14)
    assert np.array_equal(out[:, :7], panel[:, -7:])
    assert np.array_equal(out[:, 7:14], panel[:, -7:])


def test_allzeros_is_all_zeros(panel: np.ndarray) -> None:
    model = create_model("AllZeros")
    model.fit(panel, cutoff=N_DAYS)
    assert not model.predict(HORIZON).any()


def test_models_package_never_imports_metrics_or_reconciliation() -> None:
    """Layout invariant: the backtest engine composes them; models must not know them."""
    import pathlib

    for src in pathlib.Path("models").glob("*.py"):
        text = src.read_text(encoding="utf-8")
        assert "from metrics" not in text, src
        assert "from reconciliation" not in text, src
        assert "import metrics" not in text, src
        assert "import reconciliation" not in text, src
