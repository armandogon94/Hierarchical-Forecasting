"""Typed loaders returning Polars LazyFrames.

``unique_id = item_id || '_' || store_id`` is constructed in exactly TWO places by
necessity -- once in SQL (``datasets/prepare.py``) and once here in Python -- and
``assert_key_parity`` below proves the two agree with the official weights file.
The mirror has no ``id`` column; inventing a different key ordering silently
misaligns forecasts against the weights and produces a meaningless WRMSSE
(AGENT-BRIEF §3.5).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from cfg.schema import WorkflowConfig

BOTTOM_KEY_PARTS = ("item_id", "store_id")
N_BOTTOM_SERIES = 30_490


class KeySetMismatchError(RuntimeError):
    """Our bottom-level key set is not exactly the Level-12 key set of the weights file."""


def unique_id_expr() -> pl.Expr:
    """The ONE Python-side definition of the bottom-level key."""
    return pl.concat_str([pl.col("item_id"), pl.col("store_id")], separator="_").alias("unique_id")


def scan_sales_long(cfg: WorkflowConfig) -> pl.LazyFrame:
    """The 59,181,090-row training fact table: ``unique_id``, ``d`` (int16), ``y`` (int16)."""
    return pl.scan_parquet(Path(cfg.DATA.INTERIM_DIR) / "sales_long.parquet")


def scan_holdout_long(cfg: WorkflowConfig) -> pl.LazyFrame:
    """The holdout actuals (``d_1942..d_1969``). Only ``06_evaluate.py`` may open this."""
    return pl.scan_parquet(Path(cfg.DATA.INTERIM_DIR) / "holdout_long.parquet")


def scan_items(cfg: WorkflowConfig) -> pl.LazyFrame:
    """The 30,490-row dimension table carrying every hierarchy key column."""
    return pl.scan_parquet(Path(cfg.DATA.INTERIM_DIR) / "items.parquet")


def scan_calendar(cfg: WorkflowConfig) -> pl.LazyFrame:
    """1,969 calendar days with ``d``, ``date``, ``wm_yr_wk``, SNAP flags and events."""
    return pl.scan_parquet(Path(cfg.DATA.INTERIM_DIR) / "calendar.parquet")


def scan_prices_daily(cfg: WorkflowConfig) -> pl.LazyFrame:
    """``unique_id``, ``d``, ``sell_price``. Rows are ABSENT where a product was not on sale."""
    return pl.scan_parquet(Path(cfg.DATA.INTERIM_DIR) / "prices_daily.parquet")


def load_official_weights(cfg: WorkflowConfig) -> pl.DataFrame:
    """The official ``weights_evaluation.csv`` -- 42,840 rows, the parity oracle."""
    path = Path(cfg.DATA.RAW_DIR) / cfg.DATA.WEIGHTS_FILE
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path)


def bottom_ids(cfg: WorkflowConfig) -> list[str]:
    """The canonical, SORTED list of bottom-level ids. Row order of the summing matrix."""
    ids = scan_items(cfg).select("unique_id").collect().get_column("unique_id").to_list()
    return sorted(ids)


def assert_key_parity(cfg: WorkflowConfig) -> int:
    """Assert SET EQUALITY between our bottom keys and Level-12 of the weights file.

    Set equality, not length equality: two 30,490-element sets can have the same size
    and disagree on every element, which is exactly the failure mode that produces a
    plausible-looking but meaningless score.
    """
    ours = set(bottom_ids(cfg))
    w = load_official_weights(cfg)
    theirs = set(
        w.filter(pl.col("Level_id") == "Level12")
        .select(
            pl.concat_str([pl.col("Agg_Level_1"), pl.col("Agg_Level_2")], separator="_").alias("k")
        )
        .get_column("k")
        .to_list()
    )
    if ours != theirs:
        only_ours = sorted(ours - theirs)[:5]
        only_theirs = sorted(theirs - ours)[:5]
        msg = (
            f"bottom key set mismatch: {len(ours)} ours vs {len(theirs)} official; "
            f"only-ours e.g. {only_ours}; only-official e.g. {only_theirs}"
        )
        raise KeySetMismatchError(msg)
    return len(ours)
