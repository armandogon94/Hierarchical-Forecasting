"""Every registered model satisfies the Protocol, and an unknown name RAISES."""

from __future__ import annotations

import numpy as np
import pytest

from models.protocols import Forecaster
from models.registry import UnknownModelError, available, create_model, load_all_models

load_all_models()  # populate the registry before parametrize() reads available()

N_SERIES, N_DAYS, HORIZON = 24, 120, 28


@pytest.fixture
def panel() -> np.ndarray:
    rng = np.random.default_rng(1337)
    return rng.poisson(1.0, size=(N_SERIES, N_DAYS)).astype(np.int32)


def test_the_registry_is_not_empty() -> None:
    assert available()


@pytest.mark.parametrize("name", available())
def test_every_registered_model_conforms(name: str, panel: np.ndarray) -> None:
    model = create_model(name, hp={}, seed=1337)
    assert isinstance(model, Forecaster)
    assert isinstance(model.name, str) and model.name
    assert model.device in {"cpu", "mps"}

    model.fit(panel, cutoff=N_DAYS)
    out = model.predict(HORIZON)
    assert out.shape == (N_SERIES, HORIZON)
    assert out.dtype == np.float64
    assert np.isfinite(out).all(), f"{name} produced non-finite forecasts"


@pytest.mark.parametrize("name", available())
def test_forecasts_are_non_negative(name: str, panel: np.ndarray) -> None:
    """Unit sales cannot be negative; a model that emits negatives has a bug."""
    model = create_model(name, hp={}, seed=1337)
    model.fit(panel, cutoff=N_DAYS)
    assert (model.predict(HORIZON) >= 0).all()


@pytest.mark.parametrize("name", available())
def test_same_seed_same_forecast(name: str, panel: np.ndarray) -> None:
    """AC #18 at the model level: identical inputs and seed -> identical output."""
    a = create_model(name, hp={}, seed=1337)
    b = create_model(name, hp={}, seed=1337)
    a.fit(panel, cutoff=N_DAYS)
    b.fit(panel, cutoff=N_DAYS)
    assert np.array_equal(a.predict(HORIZON), b.predict(HORIZON))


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
