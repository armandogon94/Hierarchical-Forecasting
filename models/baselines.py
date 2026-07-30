"""Baselines. The bar, not the filler.

``SeasonalNaive(7)`` is surprisingly strong on M5 and beating it is the actual task;
``AllZeros`` is the calibration reference that proves the metric is sane. A leaderboard
without a baseline row is not a leaderboard.

The three models here are hand-written NumPy -- no ``statsforecast`` -- because they
are trivial and because a dependency-free baseline is the thing you trust when a
library's number looks strange.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from models.registry import register


class NotFittedError(RuntimeError):
    """``predict`` was called before ``fit``."""


class _BottomForecaster:
    """Shared plumbing: remembers the fitted panel and enforces fit-before-predict."""

    _name = "abstract"

    def __init__(self, hp: dict[str, Any] | None = None, seed: int = 1337) -> None:
        self.hp = hp or {}
        self.seed = seed
        self._y: NDArray[np.int32] | None = None
        self._cutoff: int | None = None

    @property
    def name(self) -> str:
        """Results-table row label."""
        return self._name

    @property
    def device(self) -> str:
        """Every baseline is pure NumPy on CPU."""
        return "cpu"

    @property
    def parameter_count(self) -> int:
        """Statistical rules have no learned scalar parameters."""
        return 0

    @property
    def family(self) -> str:
        """Published architecture family."""
        return "statistical baseline"

    @property
    def library(self) -> str:
        """Implementation library and version."""
        return f"numpy {np.__version__}"

    @property
    def implementation_note(self) -> str:
        """Capacity-count convention for the published comparison."""
        return "Deterministic statistical rule with zero trainable parameters."

    @property
    def resolved_params(self) -> dict[str, Any]:
        """Complete baseline configuration."""
        return {**self.hp, "seed": self.seed}

    def fit(self, y_train: NDArray[np.int32], cutoff: int) -> None:
        """Store the training panel. These models have no parameters to estimate."""
        self._y = y_train
        self._cutoff = cutoff

    def _fitted(self) -> NDArray[np.int32]:
        if self._y is None:
            msg = f"{self._name}: fit() must be called before predict()"
            raise NotFittedError(msg)
        return self._y

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Subclass responsibility."""
        raise NotImplementedError


@register("AllZeros")
class AllZeros(_BottomForecaster):
    """Forecast zero everywhere.

    Not a joke row: 68.0% of M5 daily observations are exactly zero (measured), so
    all-zeros is a genuinely competitive-looking predictor and its WRMSSE is the fixed
    reference point that proves the metric is calibrated.
    """

    _name = "AllZeros"

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Zeros, shaped ``(n_bottom, horizon)``."""
        return np.zeros((self._fitted().shape[0], horizon), dtype=np.float64)


@register("Naive")
class Naive(_BottomForecaster):
    """Repeat the last observed day for the whole horizon."""

    _name = "Naive"

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """The last training column, tiled ``horizon`` times."""
        last = self._fitted()[:, -1].astype(np.float64)
        return np.repeat(last[:, None], horizon, axis=1)


@register("SeasonalNaive")
class SeasonalNaive(_BottomForecaster):
    """Repeat the last full seasonal cycle. ``season_length`` defaults to 7.

    Weekly seasonality dominates retail demand, and this is the model to beat.
    ``season_length`` comes from ``cfg``, never from a literal in this file.
    """

    _name = "SeasonalNaive(7)"

    def __init__(self, hp: dict[str, Any] | None = None, seed: int = 1337) -> None:
        super().__init__(hp, seed)
        self.season_length = int(self.hp.get("season_length", 7))
        self._name = f"SeasonalNaive({self.season_length})"

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Tile the last ``season_length`` days out to ``horizon``."""
        y = self._fitted()
        m = self.season_length
        if y.shape[1] < m:
            msg = f"need >= {m} training days for SeasonalNaive({m}), got {y.shape[1]}"
            raise NotFittedError(msg)
        cycle = y[:, -m:].astype(np.float64)
        reps = int(np.ceil(horizon / m))
        return np.tile(cycle, (1, reps))[:, :horizon]


# ─────────────────────────────────────────────────────────────────────────────
# Intermittent-demand classical family -- thin statsforecast adapters.
#
# WHY these exist: 68.0% of M5 daily observations are exactly zero (measured), so
# MSE-optimal methods chase a conditional mean that is almost never observed. The
# Croston family models demand SIZE and demand INTERVAL separately, which is the
# textbook answer to intermittency.
#
# Whether that actually helps here is an empirical question this repo answers with a
# number rather than an assumption -- see reports/RESULTS.md.
#
# MEASURED per-model cost for the full 30,490-series bottom level (this machine,
# n_jobs=8, 1,941 training days), extrapolated from a 1,000-series probe:
#   CrostonClassic 2.3 min · CrostonSBA 3.1 min · CrostonOptimized 2.5 min
#   ADIDA 2.5 min · IMAPA 2.9 min · TSB 3.5 min · AutoETS 177 min  <-- over budget
# ─────────────────────────────────────────────────────────────────────────────


class _StatsForecastAdapter(_BottomForecaster):
    """Wrap a ``statsforecast`` model behind the same Protocol as everything else.

    ``statsforecast.forecast()`` fits and predicts in one call, so ALL the cost is
    attributed to ``fit()`` and ``predict()`` is a slice. Reporting it the other way
    round would make the compute table misleading.

    ``statsforecast`` is imported lazily inside ``fit`` so that stages which never use
    it (baselines, GBM) do not pay a multi-second import.
    """

    _n_jobs = 8  # measured sweet spot on 4P+6E cores; -1 oversubscribes the E-cores
    _horizon_hint = 28  # statsforecast fits and forecasts together, so h is needed at fit time

    @property
    def family(self) -> str:
        """Published architecture family."""
        return "intermittent-demand statistical model"

    @property
    def library(self) -> str:
        """Implementation library and exact installed version."""
        import importlib.metadata

        return f"statsforecast {importlib.metadata.version('statsforecast')}"

    def _build_model(self) -> Any:
        """Return the concrete statsforecast model instance."""
        raise NotImplementedError

    def fit(self, y_train: NDArray[np.int32], cutoff: int) -> None:
        """Fit and forecast in one pass, caching the horizon."""
        super().fit(y_train, cutoff)
        import polars as pl
        from statsforecast import StatsForecast

        n_series, n_days = y_train.shape
        long = pl.DataFrame(
            {
                "unique_id": np.repeat(np.arange(n_series, dtype=np.int32), n_days),
                "ds": np.tile(np.arange(n_days, dtype=np.int32), n_series),
                "y": y_train.reshape(-1).astype(np.float32),
            }
        )
        sf = StatsForecast(models=[self._build_model()], freq=1, n_jobs=self._n_jobs)
        self._fc = sf.forecast(df=long, h=self._horizon_hint)

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Reshape the cached forecast to ``(n_bottom, horizon)``, clipped at zero."""
        if getattr(self, "_fc", None) is None:
            msg = f"{self._name}: fit() must be called before predict()"
            raise NotFittedError(msg)
        n_series = self._fitted().shape[0]
        col = next(c for c in self._fc.columns if c not in ("unique_id", "ds"))
        arr = self._fc.get_column(col).to_numpy().reshape(n_series, -1)[:, :horizon]
        # Negative unit sales are not a thing; Croston/TSB can emit tiny negatives.
        return np.clip(arr.astype(np.float64), 0.0, None)


@register("CrostonClassic")
class CrostonClassic(_StatsForecastAdapter):
    """Croston's method: exponentially smoothed demand size / demand interval."""

    _name = "CrostonClassic"

    def _build_model(self) -> Any:
        from statsforecast.models import CrostonClassic as _M

        return _M()


@register("CrostonSBA")
class CrostonSBA(_StatsForecastAdapter):
    """Syntetos-Boylan approximation -- Croston with the known bias correction."""

    _name = "CrostonSBA"

    def _build_model(self) -> Any:
        from statsforecast.models import CrostonSBA as _M

        return _M()


@register("CrostonOptimized")
class CrostonOptimized(_StatsForecastAdapter):
    """Croston with the smoothing parameter optimised per series."""

    _name = "CrostonOptimized"

    def _build_model(self) -> Any:
        from statsforecast.models import CrostonOptimized as _M

        return _M()


@register("ADIDA")
class ADIDA(_StatsForecastAdapter):
    """Aggregate-Disaggregate Intermittent Demand Approach: temporal aggregation first."""

    _name = "ADIDA"

    def _build_model(self) -> Any:
        from statsforecast.models import ADIDA as _M

        return _M()


@register("IMAPA")
class IMAPA(_StatsForecastAdapter):
    """Intermittent Multiple Aggregation Prediction Algorithm -- ADIDA over many scales."""

    _name = "IMAPA"

    def _build_model(self) -> Any:
        from statsforecast.models import IMAPA as _M

        return _M()


@register("TSB")
class TSB(_StatsForecastAdapter):
    """Teunter-Syntetos-Babai: updates demand PROBABILITY every period, not just on demand.

    ``alpha_d`` / ``alpha_p`` come from ``cfg/hp_classical.json``; the defaults here
    are only used by the protocol-conformance test, which passes an empty grid.
    """

    _name = "TSB"

    def _build_model(self) -> Any:
        from statsforecast.models import TSB as _M

        return _M(
            alpha_d=float(self.hp.get("alpha_d", 0.2)),
            alpha_p=float(self.hp.get("alpha_p", 0.2)),
        )
