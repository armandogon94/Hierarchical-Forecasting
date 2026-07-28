"""Price features.

Like the calendar, ``sell_prices.csv`` covers the forecast window: Walmart set the
price before the week began, so a future price is known at forecast time. Standard M5
practice, not leakage. No sales figure is read here.

SCOPE NOTE (published in the README limitations rather than buried): price rank within
department is not implemented. Computing a per-day within-department rank over the
47.7 M-row daily price table costs more than the feature is worth at this budget, so
this module ships price LEVEL, price MOMENTUM (vs the item's own trailing mean) and
WEEKS-SINCE-CHANGE, and the rank is listed as future work. Saying so is the point --
quietly shipping three features while documenting four is how a repo stops being
trustworthy.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from datasets.panel import scan_prices_daily


def price_matrix(
    cfg: WorkflowConfig,
    bottom_ids: tuple[str, ...] | list[str],
    d_from: int,
    d_to: int,
) -> NDArray[np.float32]:
    """``(n_series, n_days)`` sell price. ``nan`` where the product was not on sale.

    ``nan`` rather than ``0.0``: LightGBM handles missing natively, and a zero price
    would be read as "extremely cheap" instead of "not stocked".
    """
    idx = {uid: i for i, uid in enumerate(bottom_ids)}
    df = (
        scan_prices_daily(cfg)
        .filter((pl.col("d") >= d_from) & (pl.col("d") <= d_to))
        .select("unique_id", "d", "sell_price")
        .collect(engine="streaming")
    )
    out = np.full((len(bottom_ids), d_to - d_from + 1), np.nan, dtype=np.float32)
    uids = df.get_column("unique_id").to_list()
    rows = np.fromiter((idx[u] for u in uids), dtype=np.int32, count=len(uids))
    cols = df.get_column("d").to_numpy().astype(np.int32) - d_from
    out[rows, cols] = df.get_column("sell_price").to_numpy().astype(np.float32)
    return out


def price_momentum(
    prices: NDArray[np.float32], reference: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Price on the target day relative to the item's own trailing mean price.

    Above 1.0 means the item is dearer than usual. Ratio rather than difference so the
    feature is comparable across a $0.98 item and a $28 item.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return (prices / reference[:, None]).astype(np.float32)


def trailing_mean_price(price_hist: NDArray[np.float32]) -> NDArray[np.float32]:
    """Mean price per series over the TRAINING window, ignoring not-on-sale days.

    A series with no price at all in the window yields an all-nan slice and therefore
    a nan mean. That is the correct answer -- the product was never on sale -- so the
    RuntimeWarning is suppressed deliberately rather than papered over with a 0.0
    that would read as "free".
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return np.nanmean(price_hist, axis=1, dtype=np.float64).astype(np.float32)


def weeks_since_price_change(price_hist: NDArray[np.float32]) -> NDArray[np.float32]:
    """Days since the sell price last changed, divided by 7. Capped at the history length.

    A recent price change is a strong demand signal; a price that has been flat for
    two years is not.
    """
    n_series, n_days = price_hist.shape
    changed = np.zeros((n_series, n_days), dtype=bool)
    changed[:, 1:] = (price_hist[:, 1:] != price_hist[:, :-1]) & ~np.isnan(price_hist[:, 1:])
    has = changed.any(axis=1)
    last = n_days - 1 - np.argmax(changed[:, ::-1], axis=1)
    out = np.where(has, (n_days - 1 - last) / 7.0, n_days / 7.0)
    return out.astype(np.float32)
