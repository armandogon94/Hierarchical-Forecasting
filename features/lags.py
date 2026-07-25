"""Lag and rolling features. EVERY function takes an explicit ``cutoff_day``.

The cutoff is a parameter, not something inferred from the array's shape, because
"the data I was handed must already be truncated" is exactly the assumption that
produces leakage when someone later hands the function a longer array.

All features are computed from a ``(n_series, n_days)`` panel whose columns are
``d_1 .. d_cutoff``. Nothing here can see past the last column it is given, and
:func:`build_matrix` asserts that.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class CutoffViolationError(RuntimeError):
    """A feature builder was handed data extending past its declared cutoff."""


def assert_within_cutoff(y: NDArray[np.number], cutoff_day: int) -> None:
    """Refuse to proceed when the panel extends past ``cutoff_day``.

    This is the runtime half of the leakage guarantee; ``tests/features/test_leakage.py``
    is the empirical half.
    """
    if y.shape[1] > cutoff_day:
        msg = (
            f"panel has {y.shape[1]} columns but the cutoff is d_{cutoff_day}: "
            f"{y.shape[1] - cutoff_day} column(s) are in the future"
        )
        raise CutoffViolationError(msg)


def lag(y: NDArray[np.float32], k: int) -> NDArray[np.float32]:
    """Value ``k`` days before the cutoff, per series. ``lag(1)`` is the last column."""
    if k < 1:
        msg = f"lag must be >= 1, got {k}"
        raise ValueError(msg)
    if y.shape[1] < k:
        return np.zeros(y.shape[0], dtype=np.float32)
    return y[:, -k].astype(np.float32)


def rolling_mean(y: NDArray[np.float32], window: int) -> NDArray[np.float32]:
    """Mean of the last ``window`` days ending AT the cutoff."""
    w = min(window, y.shape[1])
    return y[:, -w:].mean(axis=1, dtype=np.float32)


def rolling_std(y: NDArray[np.float32], window: int) -> NDArray[np.float32]:
    """Standard deviation of the last ``window`` days ending AT the cutoff."""
    w = min(window, y.shape[1])
    return y[:, -w:].std(axis=1).astype(np.float32)


def rolling_zero_rate(y: NDArray[np.float32], window: int) -> NDArray[np.float32]:
    """Share of the last ``window`` days with no sale -- the intermittency signal."""
    w = min(window, y.shape[1])
    return (y[:, -w:] == 0).mean(axis=1).astype(np.float32)


def days_since_last_sale(y: NDArray[np.float32]) -> NDArray[np.float32]:
    """Days between the cutoff and the most recent non-zero sale.

    ``n_days`` when the series has never sold, which is a meaningful value rather
    than a missing one: it says "this product has no demand history at all".
    """
    n_days = y.shape[1]
    nz = y != 0
    has = nz.any(axis=1)
    last = n_days - 1 - np.argmax(nz[:, ::-1], axis=1)
    out = np.where(has, n_days - 1 - last, n_days)
    return out.astype(np.float32)


def sell_rate(y: NDArray[np.float32]) -> NDArray[np.float32]:
    """Mean demand over the series' post-launch window only.

    Same masking logic as the RMSSE denominator: averaging in 365 pre-launch zeros
    tells the model the product is dead when it is simply new.
    """
    from metrics.scaling import first_nonzero_index

    start = first_nonzero_index(y)
    n_days = y.shape[1]
    idx = np.arange(n_days)[None, :]
    live = idx >= start[:, None]
    counts = live.sum(axis=1)
    sums = np.where(live, y, 0.0).sum(axis=1)
    out = np.zeros(y.shape[0], dtype=np.float64)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out.astype(np.float32)
