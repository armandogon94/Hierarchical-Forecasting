"""Assemble the fold feature frame. REFUSES to read past its cutoff.

**Design: direct multi-horizon.** One row per ``(series, origin, horizon step)``.
Series-level features are computed from ``d_1..d_origin`` only; the target day's
calendar and price are attached because both are genuinely known in advance.

Why this shape rather than the usual 59 M-row long panel with shifted lags: it makes
the leakage guarantee mechanical. A row's series features are a pure function of a
matrix slice that ENDS at the origin, so proving no future leaks in is a matter of
checking one slice bound, not auditing dozens of ``shift()`` calls. The leakage test
(AC #8) then verifies it empirically by spiking every post-cutoff day with 1e6 and
asserting every feature column is bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from features import calendar as cal_mod
from features import lags as lag_mod
from features import prices as price_mod
from features.lags import assert_within_cutoff

LAGS = (1, 7, 14, 28)
ROLL_WINDOWS = (7, 28, 180)


@dataclass(frozen=True, slots=True)
class DesignMatrix:
    """A design matrix plus everything needed to interpret it."""

    x: NDArray[np.float32]
    y: NDArray[np.float32] | None
    columns: tuple[str, ...]
    n_series: int
    horizon: int

    @property
    def n_rows(self) -> int:
        """Number of training/prediction rows."""
        return self.x.shape[0]


def _series_features(
    y_hist: NDArray[np.float32], origin: int
) -> tuple[dict[str, NDArray[np.float32]], tuple[str, ...]]:
    """Features from a series' own history up to and including ``origin``.

    ``y_hist`` MUST be ``d_1..d_origin``. :func:`assert_within_cutoff` enforces it.
    """
    assert_within_cutoff(y_hist, origin)
    feats: dict[str, NDArray[np.float32]] = {}
    for k in LAGS:
        feats[f"lag_{k}"] = lag_mod.lag(y_hist, k)
    for w in ROLL_WINDOWS:
        feats[f"rmean_{w}"] = lag_mod.rolling_mean(y_hist, w)
        feats[f"rstd_{w}"] = lag_mod.rolling_std(y_hist, w)
    feats["zero_rate_28"] = lag_mod.rolling_zero_rate(y_hist, 28)
    feats["days_since_sale"] = lag_mod.days_since_last_sale(y_hist)
    feats["sell_rate"] = lag_mod.sell_rate(y_hist)
    return feats, tuple(feats)


def _static_codes(items: pl.DataFrame) -> dict[str, NDArray[np.int32]]:
    """Integer codes for the categorical hierarchy keys, in canonical id order."""
    it = items.sort("unique_id")
    return {
        col: it.get_column(col).cast(pl.Categorical).to_physical().to_numpy().astype(np.int32)
        for col in ("item_id", "dept_id", "cat_id", "store_id", "state_id")
    }


def build_block(
    cfg: WorkflowConfig,
    items: pl.DataFrame,
    bottom_ids: tuple[str, ...],
    y_full: NDArray[np.int32],
    origin: int,
    horizon: int,
    *,
    with_target: bool,
) -> DesignMatrix:
    """One origin's block: ``n_series x horizon`` rows.

    ``y_full`` may be longer than ``origin`` -- the target columns are needed when
    ``with_target`` is True -- but ONLY ``y_full[:, :origin]`` reaches the features.
    That single slice is the whole leakage argument.
    """
    y_hist = y_full[:, :origin].astype(np.float32)
    n_series = y_hist.shape[0]
    target_days = list(range(origin + 1, origin + horizon + 1))

    series_feats, series_cols = _series_features(y_hist, origin)
    statics = _static_codes(items)
    states = items.sort("unique_id").get_column("state_id").to_numpy()

    cal = cal_mod.calendar_frame(cfg)
    day_feats = cal_mod.day_features(cal, target_days)
    snap = cal_mod.snap_for_states(cal, states, target_days)

    price_hist = price_mod.price_matrix(cfg, bottom_ids, max(1, origin - 364), origin)
    ref_price = price_mod.trailing_mean_price(price_hist)
    weeks_since = price_mod.weeks_since_price_change(price_hist)
    price_future = price_mod.price_matrix(cfg, bottom_ids, target_days[0], target_days[-1])
    momentum = price_mod.price_momentum(price_future, ref_price)

    cols: list[str] = []
    blocks: list[NDArray[np.float32]] = []

    def add(name: str, arr: NDArray[np.number]) -> None:
        cols.append(name)
        blocks.append(np.asarray(arr, dtype=np.float32).reshape(-1, 1))

    # Broadcast the per-series features across the horizon, and the per-day features
    # across series. ravel(order="C") keeps rows grouped as (series, step).
    for name in series_cols:
        add(name, np.repeat(series_feats[name], horizon))
    for name, arr in statics.items():
        add(name, np.repeat(arr, horizon))
    for name, arr in day_feats.items():
        add(name, np.tile(arr, n_series))
    add("snap", snap.ravel())
    add("horizon_step", np.tile(np.arange(1, horizon + 1, dtype=np.float32), n_series))
    add("sell_price", price_future.ravel())
    add("price_momentum", momentum.ravel())
    add("weeks_since_price_change", np.repeat(weeks_since, horizon))

    x = np.hstack(blocks)
    y: NDArray[np.float32] | None = None
    if with_target:
        y = y_full[:, origin : origin + horizon].astype(np.float32).ravel()

    return DesignMatrix(x=x, y=y, columns=tuple(cols), n_series=n_series, horizon=horizon)


def build_training_frame(
    cfg: WorkflowConfig,
    items: pl.DataFrame,
    bottom_ids: tuple[str, ...],
    y_train: NDArray[np.int32],
    cutoff: int,
    horizon: int,
    n_origins: int,
    origin_stride: int,
) -> DesignMatrix:
    """Stack several historical origins into one training frame.

    Origins step back from ``cutoff - horizon`` so every training row has a fully
    observed target inside the training window. The most recent origin is
    ``cutoff - horizon``, never ``cutoff``.
    """
    origins = [cutoff - horizon - i * origin_stride for i in range(n_origins)]
    origins = [o for o in origins if o > max(ROLL_WINDOWS) + max(LAGS)]
    if not origins:
        msg = f"no usable training origins for cutoff d_{cutoff}, horizon {horizon}"
        raise ValueError(msg)

    parts = [
        build_block(cfg, items, bottom_ids, y_train, o, horizon, with_target=True)
        for o in sorted(origins)
    ]
    return DesignMatrix(
        x=np.vstack([p.x for p in parts]),
        y=np.concatenate([p.y for p in parts if p.y is not None]),
        columns=parts[0].columns,
        n_series=parts[0].n_series,
        horizon=horizon,
    )


def build_predict_frame(
    cfg: WorkflowConfig,
    items: pl.DataFrame,
    bottom_ids: tuple[str, ...],
    y_train: NDArray[np.int32],
    cutoff: int,
    horizon: int,
) -> DesignMatrix:
    """The single block at the real cutoff, with no target."""
    return build_block(cfg, items, bottom_ids, y_train, cutoff, horizon, with_target=False)
