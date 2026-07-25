"""Calendar features.

Calendar attributes of a FUTURE day are legitimately known in advance -- we know that
d_1942 is a Saturday and whether SNAP benefits are issued in Texas that day. Using
them is standard M5 practice and is not leakage. Using the *sales* of that day would
be, and nothing here touches sales at all.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from datasets.panel import scan_calendar

SNAP_BY_STATE = {
    "CA": "snap_CA",
    "TX": "snap_TX",
    "WI": "snap_WI",
    # The synthetic fixture retains the established calendar column contract while
    # using identifiers that cannot be mistaken for Walmart data.
    "SYN_A": "snap_CA",
    "SYN_B": "snap_TX",
    "SYN_C": "snap_WI",
}


def calendar_frame(cfg: WorkflowConfig) -> pl.DataFrame:
    """Numeric calendar table keyed by ``d``, covering all 1,969 days.

    Event names are encoded as small integer codes rather than one-hots: LightGBM
    splits on them natively as categoricals and 30-odd one-hot columns would triple
    the width of a 6.8 M-row design matrix for no measured gain.
    """
    cal = scan_calendar(cfg).collect()
    out = cal.select(
        pl.col("d").cast(pl.Int32),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
        (pl.col("event_name_1") != "NA").fill_null(value=False).cast(pl.Int8).alias("has_event_1"),
        (pl.col("event_name_2") != "NA").fill_null(value=False).cast(pl.Int8).alias("has_event_2"),
        pl.col("event_type_1")
        .fill_null("NA")
        .cast(pl.Categorical)
        .to_physical()
        .cast(pl.Int8)
        .alias("event_type_1_code"),
    )
    return out.with_columns(_days_to_next_event(out).alias("days_to_next_event"))


def _days_to_next_event(cal: pl.DataFrame) -> pl.Series:
    """Days until the next calendar event, capped at 28. Purely forward-looking on DATES."""
    has_event = (cal.get_column("has_event_1") | cal.get_column("has_event_2")).to_numpy()
    n = len(has_event)
    out = np.full(n, 28, dtype=np.int16)
    countdown = 28
    for i in range(n - 1, -1, -1):
        countdown = 0 if has_event[i] else min(countdown + 1, 28)
        out[i] = countdown
    return pl.Series("days_to_next_event", out)


def snap_for_states(
    cal: pl.DataFrame, states: NDArray[np.object_], days: list[int]
) -> NDArray[np.int8]:
    """SNAP flag per ``(series, day)``, selecting each series' own state column.

    Returns ``(n_series, len(days))``. A national SNAP column would be wrong: SNAP
    issuance schedules differ by state and that difference is a real demand driver.
    """
    idx = {int(d): i for i, d in enumerate(cal.get_column("d").to_list())}
    rows = [idx[d] for d in days]
    per_state = {
        st: cal.get_column(col).to_numpy()[rows].astype(np.int8)
        for st, col in SNAP_BY_STATE.items()
    }
    out = np.empty((len(states), len(days)), dtype=np.int8)
    for st, vals in per_state.items():
        out[states == st] = vals
    return out


def day_features(cal: pl.DataFrame, days: list[int]) -> dict[str, NDArray[np.number]]:
    """Per-day feature vectors for the target days, shared across all series."""
    idx = {int(d): i for i, d in enumerate(cal.get_column("d").to_list())}
    rows = [idx[d] for d in days]
    cols = (
        "wday",
        "month",
        "year",
        "has_event_1",
        "has_event_2",
        "event_type_1_code",
        "days_to_next_event",
    )
    return {c: cal.get_column(c).to_numpy()[rows] for c in cols}
