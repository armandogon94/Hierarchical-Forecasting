"""A 3-series hierarchy where WRMSSE has a closed form, worked out by hand.

Testing a metric against another implementation of the same metric tests nothing.
This test derives the answer with arithmetic in the docstring so a reader can check it.
"""

from __future__ import annotations

import numpy as np
import pytest

from metrics.scaling import scale_denominator
from metrics.wrmsse import MetricShapeError, WrmsseAccumulator, rmsse, wrmsse

# ── the hand-worked fixture ───────────────────────────────────────────────────
# ruff: noqa: ERA001 -- the block below is an arithmetic derivation, not dead code
#
# Two bottom series A, B and their total T. h = 2.
#
#   A train [1, 2, 3, 4]      diffs [1,1,1]                 denom_A = 1
#   B train [0, 0, 2, 4]      launches at index 2, diff [2]  denom_B = 4
#   T train [1, 2, 5, 8]      diffs [1,3,3]                 denom_T = 19/3
#
#   A actual [5, 6]  forecast [4, 4]  errors [1,2]  MSE 2.5   RMSSE_A = sqrt(2.5)
#   B actual [6, 8]  forecast [4, 4]  errors [2,4]  MSE 10    RMSSE_B = sqrt(10/4)
#                                                            = sqrt(2.5)
#   T actual [11,14] forecast [8, 8]  errors [3,6]  MSE 22.5  RMSSE_T = sqrt(22.5/(19/3))
#
#   level 1 = RMSSE_T                       (single series, weight 1.0)
#   level 2 = 0.4*RMSSE_A + 0.6*RMSSE_B = sqrt(2.5)
#   WRMSSE  = (RMSSE_T + sqrt(2.5)) / 2

Y_TRAIN = np.array([[1, 2, 5, 8], [1, 2, 3, 4], [0, 0, 2, 4]])  # T, A, B in canonical order
Y_TRUE = np.array([[11, 14], [5, 6], [6, 8]])
Y_PRED = np.array([[8.0, 8.0], [4.0, 4.0], [4.0, 4.0]])
WEIGHTS = np.array([1.0, 0.4, 0.6])
LEVELS = [1, 2, 2]

RMSSE_A = np.sqrt(2.5)
RMSSE_T = np.sqrt(22.5 / (19 / 3))
EXPECTED_WRMSSE = (RMSSE_T + RMSSE_A) / 2


def _scales() -> np.ndarray:
    return scale_denominator(Y_TRAIN, mask_leading_zeros=True)


def test_the_hand_computed_denominators() -> None:
    assert _scales() == pytest.approx([19 / 3, 1.0, 4.0])


def test_per_series_rmsse_matches_the_closed_form() -> None:
    assert rmsse(Y_TRUE, Y_PRED, _scales()) == pytest.approx([RMSSE_T, RMSSE_A, RMSSE_A])


def test_wrmsse_matches_the_closed_form() -> None:
    got = wrmsse(Y_TRUE, Y_PRED, _scales(), WEIGHTS, LEVELS)
    assert got.wrmsse == pytest.approx(EXPECTED_WRMSSE, rel=1e-6)
    assert got.per_level[1] == pytest.approx(RMSSE_T, rel=1e-6)
    assert got.per_level[2] == pytest.approx(RMSSE_A, rel=1e-6)


def test_wrmsse_is_the_UNWEIGHTED_mean_over_levels() -> None:
    """Level 12 has 30,490 series and level 1 has one; they still count equally."""
    got = wrmsse(Y_TRUE, Y_PRED, _scales(), WEIGHTS, LEVELS)
    assert got.wrmsse == pytest.approx(np.mean([got.per_level[1], got.per_level[2]]), rel=1e-12)


def test_a_perfect_forecast_scores_zero() -> None:
    got = wrmsse(Y_TRUE, Y_TRUE.astype(np.float64), _scales(), WEIGHTS, LEVELS)
    assert got.wrmsse == pytest.approx(0.0)


def test_row_count_disagreement_raises() -> None:
    with pytest.raises(MetricShapeError):
        wrmsse(Y_TRUE, Y_PRED, _scales()[:2], WEIGHTS, LEVELS)


def test_excluded_series_are_reported_not_hidden() -> None:
    """A series with no usable scale must be counted out loud, not silently dropped."""
    scales = _scales().copy()
    scales[2] = np.nan
    got = wrmsse(Y_TRUE, Y_PRED, scales, WEIGHTS, LEVELS)
    assert got.n_series_excluded[2] == 1
    assert got.weight_covered[2] == pytest.approx(0.4)
    assert got.per_level[2] == pytest.approx(RMSSE_A)  # renormalised over covered mass


def test_accumulator_reports_mean_and_spread() -> None:
    """House rule: never a fold number without its spread."""
    acc = WrmsseAccumulator()
    acc.reset()
    for pred in (Y_PRED, Y_PRED * 1.1, Y_PRED * 0.9):
        acc.update(wrmsse(Y_TRUE, pred, _scales(), WEIGHTS, LEVELS))
    assert acc.n_folds == 3
    assert acc.stdev() > 0
    assert np.isfinite(acc.mean())


def test_single_fold_stdev_is_zero_not_nan() -> None:
    acc = WrmsseAccumulator()
    acc.update(wrmsse(Y_TRUE, Y_PRED, _scales(), WEIGHTS, LEVELS))
    assert acc.stdev() == 0.0
