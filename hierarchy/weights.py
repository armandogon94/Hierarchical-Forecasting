"""The official M5 dollar-sales weights, recomputed from scratch and PROVEN correct.

A weight is the share of the level's total dollar sales that a series accounted for
over the **last 28 training days**, so weights sum to exactly 1.0 within each of the
12 levels. That is what makes WRMSSE the *unweighted mean* of 12 per-level weighted
RMSSE scores.

This module exists so the metric is verifiable rather than assumed. Recomputing all
42,840 weights and agreeing with Walmart's published ``weights_evaluation.csv`` to
1e-6 is the only evidence that our series ordering, our key construction and our
window are all simultaneously right. A wrong metric silently invalidates every other
number in the repo, so this is a BLOCKING gate (AC #3, docs/adr/0002).

MEASURED, 2026-07-25: the window is ``d_1914..d_1941`` and total dollar sales over it
is 3,900,976.02, matching the official file's per-level ``Dollar_Sales`` total.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from datasets.panel import load_official_weights, scan_prices_daily, scan_sales_long
from hierarchy.spec import HierarchySpec, series_frame


class WeightParityError(RuntimeError):
    """Recomputed weights disagree with the official file beyond tolerance."""


class WeightWindowError(ValueError):
    """A requested dollar-sales window extends before the first dataset day."""


class CutoffWeightVector(np.ndarray):
    """Read-only weight vector carrying the dollar-sales window that produced it."""

    weight_window: tuple[int, int]

    def __new__(
        cls,
        values: NDArray[np.float64],
        weight_window: tuple[int, int],
    ) -> CutoffWeightVector:
        obj = np.asarray(values, dtype=np.float64).view(cls)
        obj.weight_window = weight_window
        obj.setflags(write=False)
        return obj

    def __array_finalize__(self, source: object) -> None:
        if source is not None and hasattr(source, "weight_window"):
            self.weight_window = source.weight_window


_WEIGHTS_CACHE: dict[tuple[str, int, int], CutoffWeightVector] = {}


def clear_weights_cache() -> None:
    """Clear the process-local cutoff-weight cache.

    Tests and long-lived callers can invalidate the cache explicitly; no cache state
    is hidden in a mutable function default.
    """
    _WEIGHTS_CACHE.clear()


def cache_weights_for_cutoff(
    cfg: WorkflowConfig,
    cutoff: int,
    weights: NDArray[np.float64],
) -> CutoffWeightVector:
    """Prime the cutoff cache with an already-computed, trusted vector.

    ``build_all`` uses this after official parity succeeds so the holdout reuses the
    exact verified bits instead of repeating a streaming aggregation.
    """
    window = weight_window_for_cutoff(cfg, cutoff)
    tagged = CutoffWeightVector(weights, window)
    key = (cfg.DATA.DATASET, cutoff, cfg.HIERARCHY.WEIGHT_WINDOW_DAYS)
    _WEIGHTS_CACHE[key] = tagged
    return tagged


@dataclass(frozen=True, slots=True)
class WeightParityReport:
    """Evidence that our weights ARE the official weights."""

    n_rows: int
    max_abs_diff: float
    max_abs_diff_dollars: float
    atol: float
    level_sums: dict[int, float]
    window: tuple[int, int]
    passed: bool

    def summary(self) -> str:
        """One-line verdict for the stage-01 DEMO output."""
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"WEIGHT PARITY: {verdict} "
            f"(max abs diff {self.max_abs_diff:.3e} over {self.n_rows:,} rows, "
            f"atol {self.atol:.0e}, window d_{self.window[0]}..d_{self.window[1]})"
        )


def dollar_sales_bottom(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    cutoff: int,
    window_days: int,
) -> NDArray[np.float64]:
    """Dollar sales per bottom series over the ``window_days`` ending at ``cutoff``.

    Units x ``sell_price``, joined per day. A ``(series, day)`` pair with no price row
    contributed no dollars -- the product was not on sale that week -- so the inner
    join is load-bearing, not a convenience.
    """
    d_from = cutoff - window_days + 1
    sales = scan_sales_long(cfg).filter((pl.col("d") >= d_from) & (pl.col("d") <= cutoff))
    prices = scan_prices_daily(cfg).filter((pl.col("d") >= d_from) & (pl.col("d") <= cutoff))

    daily = (
        sales.join(prices, on=["unique_id", "d"], how="inner")
        .select("unique_id", "d", (pl.col("y") * pl.col("sell_price")).alias("dollars"))
        .sort(["unique_id", "d"])
        .collect(engine="streaming")
    )

    idx = {uid: i for i, uid in enumerate(spec.bottom_ids)}
    out = np.zeros(spec.n_bottom, dtype=np.float64)
    current_uid: str | None = None
    daily_dollars: list[float] = []
    for uid, _day, dollars in daily.iter_rows():
        if uid != current_uid:
            if current_uid is not None:
                out[idx[current_uid]] = fsum(daily_dollars)
            current_uid = uid
            daily_dollars = [float(dollars)]
        else:
            daily_dollars.append(float(dollars))
    if current_uid is not None:
        out[idx[current_uid]] = fsum(daily_dollars)
    return out


def compute_weights(
    s: sp.csr_matrix,
    ds_bottom: NDArray[np.float64],
    spec: HierarchySpec,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Aggregate dollar sales through ``S``, then normalise WITHIN each level.

    Returns ``(dollar_sales_all, weights)``, both length ``spec.n_series``, in the
    spec's canonical row order.
    """
    ds_all: NDArray[np.float64] = s.astype(np.float64) @ ds_bottom
    weights = np.zeros_like(ds_all)
    for lv in spec.levels:
        sl = spec.level_slice(lv.level)
        total = ds_all[sl].sum()
        if total <= 0:
            msg = f"level {lv.level} has non-positive total dollar sales ({total})"
            raise WeightParityError(msg)
        weights[sl] = ds_all[sl] / total
    return ds_all, weights


def weight_window_for_cutoff(cfg: WorkflowConfig, cutoff: int) -> tuple[int, int]:
    """Return the configured trailing dollar-sales window ending at ``cutoff``."""
    window_days = cfg.HIERARCHY.WEIGHT_WINDOW_DAYS
    start = cutoff - window_days + 1
    if start < 1:
        msg = (
            f"weight window d_{start}..d_{cutoff} starts before d_1 "
            f"(cutoff={cutoff}, window_days={window_days})"
        )
        raise WeightWindowError(msg)
    return start, cutoff


def weights_for_cutoff(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    cutoff: int,
) -> CutoffWeightVector:
    """Compute origin-local WRMSSE weights from the final training window.

    Results are cached by ``(dataset, cutoff, window_days)`` because dollar-sales
    calculation scans both the sales and price panels. Returned arrays are read-only
    so one caller cannot corrupt a cached vector for another fold.
    """
    weight_window_for_cutoff(cfg, cutoff)
    window_days = cfg.HIERARCHY.WEIGHT_WINDOW_DAYS
    key = (cfg.DATA.DATASET, cutoff, window_days)
    cached = _WEIGHTS_CACHE.get(key)
    if cached is not None:
        return cached

    ds_bottom = dollar_sales_bottom(cfg, spec, cutoff, window_days)
    _ds_all, weights = compute_weights(s, ds_bottom, spec)
    return cache_weights_for_cutoff(cfg, cutoff, weights)


def verify_against_official(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    weights: NDArray[np.float64],
    ds_all: NDArray[np.float64],
    window: tuple[int, int],
) -> WeightParityReport:
    """Join our 42,840 weights against the official file and measure the worst row.

    The join is on ``(Level_id, Agg_Level_1, Agg_Level_2)`` -- never positional. A
    positional comparison would pass whenever both files happen to sort the same way
    and would hide exactly the misalignment this check exists to catch.
    """
    official = load_official_weights(cfg)
    ours = series_frame(spec).with_columns(
        pl.Series("our_weight", weights), pl.Series("our_dollars", ds_all)
    )
    joined = ours.join(
        official.select("Level_id", "Agg_Level_1", "Agg_Level_2", "Dollar_Sales", "weight"),
        on=["Level_id", "Agg_Level_1", "Agg_Level_2"],
        how="left",
    )

    missing = joined.filter(pl.col("weight").is_null())
    if missing.height:
        sample = missing.head(3).select("Level_id", "Agg_Level_1", "Agg_Level_2").rows()
        msg = (
            f"{missing.height} of {joined.height} series have no row in the official "
            f"weights file, e.g. {sample}. Key construction or level ordering is wrong."
        )
        raise WeightParityError(msg)

    diff = (joined.get_column("our_weight") - joined.get_column("weight")).abs().to_numpy()
    diff_dollars = (
        (joined.get_column("our_dollars") - joined.get_column("Dollar_Sales")).abs().to_numpy()
    )
    atol = cfg.HIERARCHY.WEIGHT_PARITY_ATOL
    max_abs = float(diff.max())

    level_sums = {lv.level: float(weights[spec.level_slice(lv.level)].sum()) for lv in spec.levels}

    return WeightParityReport(
        n_rows=joined.height,
        max_abs_diff=max_abs,
        max_abs_diff_dollars=float(diff_dollars.max()),
        atol=atol,
        level_sums=level_sums,
        window=window,
        passed=bool(max_abs < atol) and joined.height == spec.n_series,
    )


def assert_parity(report: WeightParityReport) -> None:
    """Blocking gate. Raises unless the parity report passed."""
    if not report.passed:
        msg = (
            f"{report.summary()}\n"
            "Do not proceed to any model. A wrong weight vector silently invalidates "
            "every WRMSSE in the repo. Check: (a) the window is the last 28 TRAINING "
            "days, (b) weights_evaluation.csv not weights_validation.csv, (c) level 11 "
            "is keyed (state_id, item_id) in that order."
        )
        raise WeightParityError(msg)


def save_weights(path: str | Path, spec: HierarchySpec, weights: NDArray[np.float64]) -> Path:
    """Persist the verified weight vector alongside its canonical row index."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    series_frame(spec).with_columns(pl.Series("weight", weights)).write_parquet(p)
    return p


def load_weights(path: str | Path) -> NDArray[np.float64]:
    """Load a persisted weight vector in canonical row order."""
    return pl.read_parquet(path).sort("row").get_column("weight").to_numpy()
