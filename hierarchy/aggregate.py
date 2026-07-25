"""Bottom panel -> all 42,840 series, by sparse matmul, in EXACT integer arithmetic.

Unit sales are counts. Aggregating them is integer addition, so the test asserts
integer EQUALITY on all 12,350 non-bottom series for all 1,941 days (AC #5), not
``allclose``. Any float creeping in here would make that test unpassable and would
be hiding a real bug.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from datasets.panel import scan_holdout_long, scan_items, scan_sales_long
from hierarchy.spec import HierarchySpec

BOTTOM_DTYPE = np.int32


class PanelShapeError(RuntimeError):
    """The materialised bottom panel does not have the expected shape or coverage."""


def load_items(cfg: WorkflowConfig) -> pl.DataFrame:
    """The 30,490-row dimension table, sorted canonically."""
    return scan_items(cfg).collect().sort("unique_id")


def bottom_panel(
    long: pl.LazyFrame,
    bottom_ids: tuple[str, ...] | list[str],
    d_from: int,
    d_to: int,
) -> NDArray[np.int32]:
    """Materialise a dense ``(n_bottom, d_to - d_from + 1)`` int32 matrix.

    30,490 x 1,941 int32 == 237 MB. That is the ONE dense array this repo allows,
    and it is dense because every reconciler and every metric wants column slices of
    it. Absent ``(series, day)`` pairs become 0, which is correct: the M5 panel is
    rectangular and a missing row means no sale.
    """
    n_days = d_to - d_from + 1
    if n_days <= 0:
        msg = f"empty day range d_{d_from}..d_{d_to}"
        raise PanelShapeError(msg)

    idx = {uid: i for i, uid in enumerate(bottom_ids)}
    df = (
        long.filter((pl.col("d") >= d_from) & (pl.col("d") <= d_to))
        .select("unique_id", "d", "y")
        .collect(engine="streaming")
    )

    out = np.zeros((len(bottom_ids), n_days), dtype=BOTTOM_DTYPE)
    uids = df.get_column("unique_id").to_list()
    rows = np.fromiter((idx[u] for u in uids), dtype=np.int32, count=len(uids))
    cols = df.get_column("d").to_numpy().astype(np.int32) - d_from
    out[rows, cols] = df.get_column("y").to_numpy().astype(BOTTOM_DTYPE)
    return out


def train_panel(cfg: WorkflowConfig, spec: HierarchySpec, cutoff: int) -> NDArray[np.int32]:
    """Bottom panel over ``d_1..d_cutoff``. Never reads past the cutoff."""
    return bottom_panel(scan_sales_long(cfg), spec.bottom_ids, 1, cutoff)


def actuals_panel(
    cfg: WorkflowConfig, spec: HierarchySpec, d_from: int, d_to: int
) -> NDArray[np.int32]:
    """Bottom-level actuals over an arbitrary window, spanning the train/holdout split.

    Days after ``DATA.N_TRAIN_DAYS`` come from ``holdout_long.parquet``; the two files
    are concatenated here and ONLY here, which is why a feature builder cannot reach
    the holdout by accident.
    """
    n_train = cfg.DATA.N_TRAIN_DAYS
    blocks: list[NDArray[np.int32]] = []
    if d_from <= n_train:
        blocks.append(
            bottom_panel(scan_sales_long(cfg), spec.bottom_ids, d_from, min(d_to, n_train))
        )
    if d_to > n_train:
        blocks.append(
            bottom_panel(scan_holdout_long(cfg), spec.bottom_ids, max(d_from, n_train + 1), d_to)
        )
    return np.hstack(blocks) if len(blocks) > 1 else blocks[0]


def aggregate(s: sp.csr_matrix, y_bottom: NDArray[np.int32]) -> NDArray[np.int32]:
    """``S @ y_bottom`` -> all 42,840 series. Exact integer arithmetic.

    42,840 x 1,941 int32 == 333 MB. Callers scoring a 28-day horizon pass a 28-column
    slice instead and never materialise the full history at aggregate level.
    """
    if y_bottom.dtype.kind not in "iu":
        msg = f"aggregation must be exact: got {y_bottom.dtype}, expected an integer dtype"
        raise PanelShapeError(msg)
    out: NDArray[np.int32] = s @ y_bottom
    return out


def aggregate_float(s: sp.csr_matrix, y_bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    """``S @ y`` for FORECASTS, which are real-valued. Kept separate from :func:`aggregate`."""
    out: NDArray[np.float64] = s.astype(np.float64) @ y_bottom
    return out
