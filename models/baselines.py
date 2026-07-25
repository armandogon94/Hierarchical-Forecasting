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
    reference point that proves the metric is calibrated (AC #7).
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
