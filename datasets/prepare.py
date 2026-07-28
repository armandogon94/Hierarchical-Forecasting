"""CSV -> columnar Parquet, exactly once. The heaviest single moment in the pipeline.

The 30,490 x 1,941 wide sales matrix becomes 59,181,090 long rows. That UNPIVOT is
done in DuckDB, which spills to disk past its ``memory_limit`` instead of OOMing;
Polars is eager by default and would OOM where DuckDB spills.
After this stage nothing ever holds the whole panel in Python again.

Leak safety by construction: the holdout actuals (``d_1942..d_1969``) are written to
a SEPARATE file that only ``hierarchy.aggregate.actuals_panel`` opens, on the scoring
path. A feature builder physically cannot read them from ``sales_long.parquet``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import duckdb

from cfg.schema import WorkflowConfig, load_workflow
from utils.logging import configure_logging, get_logger
from utils.resources import ResourceMonitor

log = get_logger(__name__)

# The mirror has NO `id` column. This is the ONE place the key is defined in SQL;
# datasets/panel.py holds the Python-side definition it must match.
UNIQUE_ID_SQL = "item_id || '_' || store_id"

_DIM_COLS = ("item_id", "dept_id", "cat_id", "store_id", "state_id")


def connect(cfg: WorkflowConfig) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection configured to spill rather than OOM."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg.DATA.DUCKDB_MEMORY_LIMIT}'")
    Path(cfg.DATA.DUCKDB_TEMP_DIR).mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{cfg.DATA.DUCKDB_TEMP_DIR}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _sales_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    """Column names of a wide sales CSV, without reading the body."""
    rel = con.sql(f"SELECT * FROM read_csv_auto('{path}') LIMIT 0")
    return list(rel.columns)


def write_calendar(con: duckdb.DuckDBPyConnection, raw: Path, out: Path) -> int:
    """calendar.csv -> calendar.parquet with an explicit integer ``d`` column.

    ``calendar.csv`` has no ``d`` column of its own; row order IS the day index
    (row 1 = d_1 = 2011-01-29). We materialise it so no later stage has to know that.
    """
    con.execute(
        f"""
        COPY (
            SELECT CAST(row_number() OVER () AS INTEGER) AS d, *
            FROM read_csv_auto('{raw / "calendar.csv"}')
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n: int = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    return n


def write_items(con: duckdb.DuckDBPyConnection, sales_csv: Path, out: Path) -> int:
    """The 30,490-row dimension table. Strings live here, never in the 59 M-row fact table."""
    dims = ", ".join(_DIM_COLS)
    con.execute(
        f"""
        COPY (
            SELECT {UNIQUE_ID_SQL} AS unique_id, {dims}
            FROM read_csv_auto('{sales_csv}')
            ORDER BY unique_id
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n: int = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    return n


class DayRangeError(RuntimeError):
    """A sales file's ``d_*`` columns do not cover the day range the config expects."""


def unpivot_sales(
    con: duckdb.DuckDBPyConnection,
    sales_csv: Path,
    out: Path,
    *,
    expect_d_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Wide -> long. Returns measured row count, unit total and zero rate.

    The ``d_*`` column labels in this mirror are ABSOLUTE in every file, including
    ``sales_test_evaluation.csv`` whose columns really are ``d_1942..d_1969``. We
    therefore never rebase them -- we assert the range instead, because a silently
    rebased holdout would score forecasts against the wrong 28 days.
    """
    cols = _sales_columns(con, sales_csv)
    day_cols = [c for c in cols if c.startswith("d_")]
    if not day_cols:
        msg = f"{sales_csv} has no d_* columns; got {cols[:8]}"
        raise ValueError(msg)

    con.execute(
        f"""
        COPY (
            SELECT
                {UNIQUE_ID_SQL} AS unique_id,
                CAST(CAST(substr(d, 3) AS INTEGER) AS SMALLINT) AS d,
                CAST(y AS SMALLINT) AS y
            FROM (
                UNPIVOT (SELECT item_id, store_id, {", ".join(f'"{c}"' for c in day_cols)}
                         FROM read_csv_auto('{sales_csv}'))
                ON COLUMNS(* EXCLUDE (item_id, store_id))
                INTO NAME d VALUE y
            )
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    rows, units, zeros, dmin, dmax, nid = con.execute(
        f"""
        SELECT count(*), sum(y), count(*) FILTER (WHERE y = 0),
               min(d), max(d), count(DISTINCT unique_id)
        FROM read_parquet('{out}')
        """
    ).fetchone()
    if expect_d_range is not None and (dmin, dmax) != expect_d_range:
        lo, hi = expect_d_range
        msg = f"{sales_csv.name} covers d_{dmin}..d_{dmax}, config expects d_{lo}..d_{hi}"
        raise DayRangeError(msg)
    return {
        "path": str(out),
        "rows": rows,
        "total_units": units,
        "zero_rate": zeros / rows,
        "d_min": dmin,
        "d_max": dmax,
        "n_series": nid,
    }


def write_prices_daily(con: duckdb.DuckDBPyConnection, raw: Path, cal: Path, out: Path) -> int:
    """sell_prices.csv (weekly) x calendar -> one row per (unique_id, d) that has a price.

    ``sell_price`` is DOUBLE, not FLOAT: at float32 the recomputed Dollar_Sales differ
    from the official file by up to 1.7e-02 dollars purely from rounding. Harmless for
    the weights (they agreed to 1.6e-09 either way) but it makes the published parity
    evidence look like a real discrepancy instead of a representation artifact.

    Not every (series, day) has a price -- a product with no price in a week was not
    on sale. Those rows are ABSENT rather than zero, which is what makes the dollar
    weights match the official file.
    """
    con.execute(
        f"""
        COPY (
            SELECT p.item_id || '_' || p.store_id AS unique_id,
                   CAST(c.d AS SMALLINT) AS d,
                   CAST(p.sell_price AS DOUBLE) AS sell_price
            FROM read_csv_auto('{raw / "sell_prices.csv"}') p
            JOIN read_parquet('{cal}') c ON c.wm_yr_wk = p.wm_yr_wk
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n: int = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    return n


def main(argv: list[str] | None = None) -> int:
    """Stage 00. Idempotent per output file; pass ``--force`` to rebuild."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild outputs that already exist")
    args = ap.parse_args(argv)

    configure_logging()
    cfg = load_workflow(args.config)
    raw = Path(cfg.DATA.RAW_DIR)
    interim = Path(cfg.DATA.INTERIM_DIR)
    interim.mkdir(parents=True, exist_ok=True)

    sales_long = interim / "sales_long.parquet"
    if sales_long.exists() and not args.force:
        log.info("prepare.skip", reason="outputs exist; pass --force to rebuild")
        return 0

    con = connect(cfg)
    with ResourceMonitor() as rm:
        cal_out = interim / "calendar.parquet"
        n_cal = write_calendar(con, raw, cal_out)
        log.info("prepare.calendar", rows=n_cal, path=str(cal_out))

        n_items = write_items(con, raw / cfg.DATA.SALES_FILE, interim / "items.parquet")
        log.info("prepare.items", rows=n_items)

        n_train = cfg.DATA.N_TRAIN_DAYS
        stats = unpivot_sales(
            con, raw / cfg.DATA.SALES_FILE, sales_long, expect_d_range=(1, n_train)
        )
        log.info("prepare.sales_long", **stats)

        if cfg.DATA.HOLDOUT_ACTUALS_FILE:
            h = cfg.BACKTEST.HORIZON
            hold = unpivot_sales(
                con,
                raw / cfg.DATA.HOLDOUT_ACTUALS_FILE,
                interim / "holdout_long.parquet",
                expect_d_range=(n_train + 1, n_train + h),
            )
            log.info("prepare.holdout_long", **hold)

        n_prices = write_prices_daily(con, raw, cal_out, interim / "prices_daily.parquet")
        log.info("prepare.prices_daily", rows=n_prices)

    # Entrypoint boundary: printing the measured figures is the point of the DEMO.
    print("\n== 00_prepare_data ==")
    print(f"  rows          = {stats['rows']:,}")
    print(f"  total_units   = {stats['total_units']:,}")
    print(f"  zero_rate     = {stats['zero_rate']:.4f}")
    print(f"  n_series      = {stats['n_series']:,}   d = {stats['d_min']}..{stats['d_max']}")
    print(f"  prices_daily  = {n_prices:,} rows")
    print(f"  wall_s        = {rm.wall_s:.1f}")
    print(f"  peak_rss_gb   = {rm.peak_rss_gb:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
