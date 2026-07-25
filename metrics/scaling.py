"""The RMSSE scale denominator -- **the bug everyone ships**.

The M5 guide defines the denominator as the mean squared one-step difference over the
training window, computed **from each series' first non-zero sale onward**. 13,435 of
30,490 M5 series (44%, MEASURED) sold nothing in their first 365 days.

The direction of the error, stated precisely because "it changes the score" is not a
useful warning: every pre-launch difference is exactly zero, so including those days
adds zeros to the mean and makes the denominator SMALLER. A smaller denominator makes
``sqrt(MSE / denominator)`` LARGER. Getting the mask wrong therefore inflates RMSSE on
the 44% of series that launch mid-panel, and makes the aggregate number
non-comparable to the leaderboard in a direction that is easy to mistake for "our
model is just worse".

Either way the number is wrong, which is why this module computes the masked
denominator *and* exposes the unmasked one -- so a test can prove the mask actually
changes the answer rather than being decorative (AC #6).

TRAIN-ONLY, always. The denominator never sees a test day.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class DegenerateScaleError(RuntimeError):
    """A series has no usable training history to scale by."""


def first_nonzero_index(y: NDArray[np.number]) -> NDArray[np.int64]:
    """Index of the first non-zero observation per row; ``n_days`` when the row is all zero."""
    nz = y != 0
    has = nz.any(axis=1)
    idx = np.argmax(nz, axis=1)
    return np.where(has, idx, y.shape[1]).astype(np.int64)


def scale_denominator(
    y_train: NDArray[np.number],
    *,
    mask_leading_zeros: bool = True,
) -> NDArray[np.float64]:
    """Mean squared one-step difference per series over the TRAINING window.

    Parameters
    ----------
    y_train
        ``(n_series, n_train_days)`` actuals. Integer or float.
    mask_leading_zeros
        ``True`` (the correct, official behaviour) starts each series at its first
        non-zero sale. ``False`` exists ONLY so a test can prove the mask is
        load-bearing -- never pass it in a scoring path.

    Returns
    -------
    ``(n_series,)`` denominators. A series with fewer than two post-launch
    observations gets ``nan``: it has no scale, and :func:`rmsse` excludes it rather
    than silently contributing ``inf``.
    """
    y = np.asarray(y_train, dtype=np.float64)
    n_series, n_days = y.shape
    if n_days < 2:
        msg = f"need at least 2 training days to difference, got {n_days}"
        raise DegenerateScaleError(msg)

    d2 = np.diff(y, axis=1) ** 2  # (n_series, n_days - 1)

    if not mask_leading_zeros:
        return d2.mean(axis=1)

    start = first_nonzero_index(y)  # first index to include as y_{t-1}
    # Difference j == y[j+1] - y[j] is in-window iff j >= start.
    j = np.arange(n_days - 1)[None, :]
    in_window = j >= start[:, None]
    counts = in_window.sum(axis=1)

    out = np.full(n_series, np.nan, dtype=np.float64)
    usable = counts > 0
    sums = np.where(in_window, d2, 0.0).sum(axis=1)
    out[usable] = sums[usable] / counts[usable]
    return out


def usable_mask(denominator: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Series that have a finite, strictly positive scale.

    A zero denominator means the series was perfectly flat after launch (e.g. one
    single sale on its last training day, or constant demand). Dividing by it yields
    ``inf``, which would swamp a weighted mean, so those series are excluded and
    their weight is redistributed by :func:`~metrics.wrmsse.weighted_rmsse`.
    """
    return np.isfinite(denominator) & (denominator > 0)
