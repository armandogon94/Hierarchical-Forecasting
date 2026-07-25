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

    ds = (
        sales.join(prices, on=["unique_id", "d"], how="inner")
        .group_by("unique_id")
        .agg((pl.col("y") * pl.col("sell_price")).sum().alias("dollars"))
        .collect(engine="streaming")
    )

    idx = {uid: i for i, uid in enumerate(spec.bottom_ids)}
    out = np.zeros(spec.n_bottom, dtype=np.float64)
    for uid, dollars in ds.iter_rows():
        out[idx[uid]] = dollars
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

    level_sums = {
        lv.level: float(weights[spec.level_slice(lv.level)].sum()) for lv in spec.levels
    }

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
