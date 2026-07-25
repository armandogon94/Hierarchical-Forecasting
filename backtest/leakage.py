"""Sentinel-spike leakage injector -- usable as a test AND as a live assertion.

The idea is blunt on purpose. Take the panel, set every day strictly after the cutoff
to 10^6, rebuild the feature frame, and compare it bit-for-bit with the un-spiked
version. If a single feature moved, that feature read the future. No amount of
careful ``shift()`` review is as convincing as this, and it keeps working when
someone adds a feature next month.

10^6 rather than a small perturbation so that even a heavily-averaged leak (a 180-day
rolling mean over one leaked day) moves the value far outside float noise.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig

SENTINEL = 1_000_000


class LeakageDetectedError(RuntimeError):
    """A feature column changed when post-cutoff data was altered."""


def inject_sentinel(y: NDArray[np.int32], cutoff: int, value: int = SENTINEL) -> NDArray[np.int32]:
    """Return a copy of ``y`` with every column strictly after ``cutoff`` set to ``value``.

    Columns are 1-indexed by day, so ``y[:, cutoff:]`` is exactly ``d_{cutoff+1}`` onward.
    """
    spiked = y.copy()
    if cutoff < y.shape[1]:
        spiked[:, cutoff:] = value
    return spiked


def compare_frames(
    clean: NDArray[np.float32],
    spiked: NDArray[np.float32],
    columns: tuple[str, ...],
) -> list[str]:
    """Return the names of columns that differ. Empty list means no leakage."""
    if clean.shape != spiked.shape:
        msg = f"frame shapes differ: {clean.shape} vs {spiked.shape}"
        raise LeakageDetectedError(msg)
    bad: list[str] = []
    for j, name in enumerate(columns):
        a, b = clean[:, j], spiked[:, j]
        both_nan = np.isnan(a) & np.isnan(b)
        if not np.array_equal(np.where(both_nan, 0.0, a), np.where(both_nan, 0.0, b)):
            bad.append(name)
    return bad


def assert_no_leakage(
    cfg: WorkflowConfig,
    items: pl.DataFrame,
    bottom_ids: tuple[str, ...],
    y_train: NDArray[np.int32],
    cutoff: int,
    horizon: int,
) -> int:
    """Build the prediction frame twice, spiked and clean, and assert they are identical.

    Returns the number of feature columns verified. Raises
    :class:`LeakageDetectedError` naming every column that moved.
    """
    from features.build import build_predict_frame

    clean = build_predict_frame(cfg, items, bottom_ids, y_train, cutoff, horizon)
    spiked_panel = inject_sentinel(y_train, cutoff)
    spiked = build_predict_frame(cfg, items, bottom_ids, spiked_panel, cutoff, horizon)

    bad = compare_frames(clean.x, spiked.x, clean.columns)
    if bad:
        msg = (
            f"{len(bad)} feature column(s) changed when d_{cutoff + 1}.. was set to "
            f"{SENTINEL:,}: {bad}. Those features read past the cutoff."
        )
        raise LeakageDetectedError(msg)
    return len(clean.columns)
