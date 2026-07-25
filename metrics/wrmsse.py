"""WRMSSE, from scratch.

    RMSSE_i   = sqrt( mean_t (y_it - yhat_it)^2  /  scale_i )
    level_j   = sum_{i in level j} w_i * RMSSE_i          (w sums to 1.0 within a level)
    WRMSSE    = mean over the 12 levels of level_j        (UNWEIGHTED mean)

The unweighted-mean form is only valid because the weights sum to exactly 1.0 within
each level -- which ``hierarchy/weights.py`` proves against Walmart's published file
rather than assuming. Read that module before trusting anything here.

This module takes arrays and returns numbers. It never reads a file (layout invariant).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from metrics.scaling import usable_mask


class MetricShapeError(RuntimeError):
    """Actuals, forecasts, weights and scales do not agree on the number of series."""


@dataclass(frozen=True, slots=True)
class WrmsseResult:
    """A WRMSSE headline plus the per-level decomposition it was averaged from."""

    wrmsse: float
    per_level: dict[int, float]
    n_series_scored: dict[int, int]
    n_series_excluded: dict[int, int]
    weight_covered: dict[int, float]

    def as_rows(self) -> list[dict[str, float | int]]:
        """Per-level rows, ready for ``reports/metrics.jsonl``."""
        return [
            {
                "level": lv,
                "rmsse": self.per_level[lv],
                "n_series": self.n_series_scored[lv],
                "n_series_excluded": self.n_series_excluded[lv],
                "weight_covered": self.weight_covered[lv],
            }
            for lv in sorted(self.per_level)
        ]


def rmsse(
    y_true: NDArray[np.number],
    y_pred: NDArray[np.number],
    scale: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Per-series RMSSE over the horizon. ``nan`` where the series has no usable scale."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        msg = f"actuals {yt.shape} and forecasts {yp.shape} disagree"
        raise MetricShapeError(msg)
    if scale.shape[0] != yt.shape[0]:
        msg = f"{scale.shape[0]} scales for {yt.shape[0]} series"
        raise MetricShapeError(msg)

    mse = ((yt - yp) ** 2).mean(axis=1)
    ok = usable_mask(scale)
    out = np.full(yt.shape[0], np.nan, dtype=np.float64)
    out[ok] = np.sqrt(mse[ok] / scale[ok])
    return out


def weighted_rmsse(
    per_series: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, int, int, float]:
    """Weighted sum of RMSSE within one level.

    Series with no usable scale are EXCLUDED and the remaining weights are
    renormalised over the covered mass. Returns
    ``(score, n_scored, n_excluded, weight_covered)`` so the caller can publish how
    much of the level was actually scored instead of quietly pretending it was all of it.
    """
    ok = np.isfinite(per_series)
    covered = float(weights[ok].sum())
    n_excluded = int((~ok).sum())
    if covered <= 0:
        return float("nan"), 0, n_excluded, 0.0
    score = float((weights[ok] * per_series[ok]).sum() / covered)
    return score, int(ok.sum()), n_excluded, covered


def wrmsse(
    y_true: NDArray[np.number],
    y_pred: NDArray[np.number],
    scale: NDArray[np.float64],
    weights: NDArray[np.float64],
    level_of_row: list[int] | NDArray[np.int_],
) -> WrmsseResult:
    """Full WRMSSE over every level present in ``level_of_row``.

    All four arrays are indexed by the hierarchy's canonical row order; nothing here
    re-sorts anything, because a metric that re-sorts its inputs can hide a
    misalignment.
    """
    levels = np.asarray(level_of_row)
    if not (
        y_true.shape[0] == y_pred.shape[0] == scale.shape[0] == weights.shape[0] == levels.shape[0]
    ):
        msg = (
            f"row-count disagreement: actuals {y_true.shape[0]}, forecasts {y_pred.shape[0]}, "
            f"scales {scale.shape[0]}, weights {weights.shape[0]}, levels {levels.shape[0]}"
        )
        raise MetricShapeError(msg)

    per_series = rmsse(y_true, y_pred, scale)

    per_level: dict[int, float] = {}
    n_scored: dict[int, int] = {}
    n_excluded: dict[int, int] = {}
    covered: dict[int, float] = {}
    for lv in sorted(set(levels.tolist())):
        sel = levels == lv
        score, ns, nx, cov = weighted_rmsse(per_series[sel], weights[sel])
        per_level[lv] = score
        n_scored[lv] = ns
        n_excluded[lv] = nx
        covered[lv] = cov

    finite = [v for v in per_level.values() if np.isfinite(v)]
    headline = float(np.mean(finite)) if finite else float("nan")

    return WrmsseResult(
        wrmsse=headline,
        per_level=per_level,
        n_series_scored=n_scored,
        n_series_excluded=n_excluded,
        weight_covered=covered,
    )


# ── stateful accumulator (house convention, REFERENCE-STYLE-GUIDE §1.5) ──────


@dataclass
class WrmsseAccumulator:
    """``reset`` / ``update`` / ``mean`` / ``stdev`` across rolling folds.

    Never report a single fold number without its spread -- that is a house rule, and
    on 28-day M5 windows the fold-to-fold spread is large enough that a single number
    is actively misleading.
    """

    _scores: list[float] = field(default_factory=list)
    _per_level: list[dict[int, float]] = field(default_factory=list)

    def reset(self) -> None:
        """Clear all accumulated folds."""
        self._scores.clear()
        self._per_level.clear()

    def update(self, result: WrmsseResult) -> None:
        """Record one fold."""
        self._scores.append(result.wrmsse)
        self._per_level.append(dict(result.per_level))

    def __call__(self, result: WrmsseResult) -> None:
        """Alias for :meth:`update`, matching the house accumulator interface."""
        self.update(result)

    @property
    def n_folds(self) -> int:
        """Folds recorded so far."""
        return len(self._scores)

    def mean(self) -> float:
        """Mean WRMSSE across folds."""
        return float(np.mean(self._scores)) if self._scores else float("nan")

    def stdev(self) -> float:
        """Population standard deviation across folds. ``0.0`` for a single fold."""
        if len(self._scores) < 2:
            return 0.0
        return float(np.std(self._scores, ddof=1))

    def per_level_mean(self) -> dict[int, float]:
        """Mean of each level's score across folds."""
        if not self._per_level:
            return {}
        levels = sorted(self._per_level[0])
        return {
            lv: float(np.mean([p[lv] for p in self._per_level if np.isfinite(p.get(lv, np.nan))]))
            for lv in levels
        }
