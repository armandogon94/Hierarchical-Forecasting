#!/usr/bin/env python
"""Generate the freely redistributable offline retail fixture.

The generator reads no dataset. Every value comes from a deterministic retail
simulation driven by ``numpy.random.default_rng(seed)``: persistent on/off demand,
weekly seasonality, slow trends, staggered launches, and slowly changing prices.
Identifiers are deliberately synthetic and cannot be confused with Walmart/M5 keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hierarchy.spec import build_spec, series_frame
from hierarchy.summing_matrix import build_s
from hierarchy.weights import compute_weights

DEFAULT_SEED = 1337
N_DAYS = 800
N_TRAIN_DAYS = 772
HORIZON = 28
WEIGHT_WINDOW_DAYS = 28
SIZE_LIMIT_BYTES = 1_000_000

STATE_STORES: dict[str, tuple[str, ...]] = {
    "SYN_A": ("SYN_A_1", "SYN_A_2", "SYN_A_3", "SYN_A_4"),
    "SYN_B": ("SYN_B_1", "SYN_B_2", "SYN_B_3"),
    "SYN_C": ("SYN_C_1", "SYN_C_2", "SYN_C_3"),
}
CATEGORY_DEPARTMENTS: dict[str, tuple[tuple[str, int], ...]] = {
    "SYNTH_FOODS": (
        ("SYNTH_FOODS_D01", 3),
        ("SYNTH_FOODS_D02", 3),
        ("SYNTH_FOODS_D03", 3),
    ),
    "SYNTH_HOME": (("SYNTH_HOME_D01", 3), ("SYNTH_HOME_D02", 3)),
    "SYNTH_LEISURE": (("SYNTH_LEISURE_D01", 3), ("SYNTH_LEISURE_D02", 2)),
}
PRICE_RANGES: dict[str, tuple[float, float]] = {
    "SYNTH_FOODS": (1.99, 14.99),
    "SYNTH_HOME": (7.99, 64.99),
    "SYNTH_LEISURE": (3.99, 39.99),
}
LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Total", ()),
    ("State", ("state_id",)),
    ("Store", ("store_id",)),
    ("Category", ("cat_id",)),
    ("Department", ("dept_id",)),
    ("State x Category", ("state_id", "cat_id")),
    ("State x Department", ("state_id", "dept_id")),
    ("Store x Category", ("store_id", "cat_id")),
    ("Store x Department", ("store_id", "dept_id")),
    ("Item", ("item_id",)),
    ("State x Item", ("state_id", "item_id")),
    ("Item x Store", ("item_id", "store_id")),
)
EXPECTED_CARDINALITIES = (1, 3, 10, 3, 7, 9, 21, 30, 70, 20, 60, 200)


class SyntheticFixtureTooLargeError(RuntimeError):
    """The generated fixture exceeded the repository's one-megabyte budget."""


class SyntheticFixtureContractError(RuntimeError):
    """The generator produced a shape that no longer matches the pipeline contract."""


def sha256_of(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def item_dimension() -> pl.DataFrame:
    """Return 20 items crossed with 10 stores: exactly 200 bottom series."""
    catalog: list[dict[str, str]] = []
    for category, departments in CATEGORY_DEPARTMENTS.items():
        item_number = 1
        for department, count in departments:
            for _ in range(count):
                catalog.append(
                    {
                        "item_id": f"{category}_{item_number:03d}",
                        "dept_id": department,
                        "cat_id": category,
                    }
                )
                item_number += 1

    rows: list[dict[str, str]] = []
    for state, stores in STATE_STORES.items():
        for store in stores:
            for item in catalog:
                rows.append(
                    {
                        "unique_id": f"{item['item_id']}_{store}",
                        **item,
                        "store_id": store,
                        "state_id": state,
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "unique_id": pl.String,
            "item_id": pl.String,
            "dept_id": pl.String,
            "cat_id": pl.String,
            "store_id": pl.String,
            "state_id": pl.String,
        },
    ).sort("unique_id")


def simulate_demand(
    items: pl.DataFrame, rng: np.random.Generator
) -> tuple[np.ndarray[Any, np.dtype[np.int16]], np.ndarray[Any, np.dtype[np.int16]]]:
    """Generate persistent intermittent demand and one-based launch days."""
    n_series = items.height
    launches = rng.integers(1, 221, size=n_series, dtype=np.int16)
    launches[0] = 1
    launches[1] = 140
    launches[2] = 220

    base_rate = rng.uniform(1.4, 4.5, size=n_series)
    trend = rng.uniform(-0.08, 0.30, size=n_series)
    weekly = np.array([0.82, 0.88, 0.96, 1.00, 1.08, 1.28, 1.38])
    values = np.zeros((n_series, N_DAYS), dtype=np.int16)

    for row in range(n_series):
        active = False
        launch = int(launches[row])
        for column in range(N_DAYS):
            day = column + 1
            if day < launch:
                continue
            if day == launch:
                active = True
            elif active:
                active = bool(rng.random() >= 0.022)
            else:
                active = bool(rng.random() < 0.014)
            if not active:
                continue

            age = (day - launch) / max(1, N_DAYS - launch)
            rate = base_rate[row] * weekly[column % 7] * (1.0 + trend[row] * age)
            units = max(1, int(rng.poisson(max(rate, 0.25))))
            if rng.random() < 0.015:
                units += int(rng.integers(2, 7))
            values[row, column] = np.int16(units)
    return values, launches


def calendar_frame(rng: np.random.Generator) -> pl.DataFrame:
    """Generate the exact calendar schema consumed by ``datasets.panel``."""
    start = date(2022, 1, 3)
    dates = [start + timedelta(days=offset) for offset in range(N_DAYS)]
    event_1 = ["SYNTH_PROMO" if day % 91 == 0 else "NA" for day in range(1, N_DAYS + 1)]
    event_type_1 = ["Promotion" if name != "NA" else "NA" for name in event_1]
    event_2 = ["SYNTH_CLEARANCE" if day % 180 == 0 else "NA" for day in range(1, N_DAYS + 1)]
    event_type_2 = ["Seasonal" if name != "NA" else "NA" for name in event_2]

    return pl.DataFrame(
        {
            "d": pl.Series(range(1, N_DAYS + 1), dtype=pl.Int32),
            "date": pl.Series(dates, dtype=pl.Date),
            "wm_yr_wk": pl.Series(
                [202201 + (day - 1) // 7 for day in range(1, N_DAYS + 1)], dtype=pl.Int64
            ),
            "weekday": pl.Series([value.strftime("%A") for value in dates], dtype=pl.String),
            "wday": pl.Series([value.weekday() + 1 for value in dates], dtype=pl.Int64),
            "month": pl.Series([value.month for value in dates], dtype=pl.Int64),
            "year": pl.Series([value.year for value in dates], dtype=pl.Int64),
            "event_name_1": pl.Series(event_1, dtype=pl.String),
            "event_type_1": pl.Series(event_type_1, dtype=pl.String),
            "event_name_2": pl.Series(event_2, dtype=pl.String),
            "event_type_2": pl.Series(event_type_2, dtype=pl.String),
            # Compatibility names retained because the feature contract expects them.
            # For this fixture they map to SYN_A, SYN_B, and SYN_C respectively.
            "snap_CA": pl.Series(rng.binomial(1, 0.25, N_DAYS), dtype=pl.Int64),
            "snap_TX": pl.Series(rng.binomial(1, 0.22, N_DAYS), dtype=pl.Int64),
            "snap_WI": pl.Series(rng.binomial(1, 0.20, N_DAYS), dtype=pl.Int64),
        }
    )


def price_frame(
    items: pl.DataFrame,
    launches: np.ndarray[Any, np.dtype[np.int16]],
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, np.ndarray[Any, np.dtype[np.float64]]]:
    """Generate plausible daily prices after each product's launch."""
    item_ids = items.get_column("item_id").unique(maintain_order=True).to_list()
    item_category = dict(items.select("item_id", "cat_id").unique().iter_rows())
    base_prices = {
        item: rng.uniform(*PRICE_RANGES[item_category[item]]) for item in sorted(item_ids)
    }
    stores = sorted(items.get_column("store_id").unique().to_list())
    store_markup = {store: rng.uniform(0.94, 1.10) for store in stores}

    matrix = np.full((items.height, N_DAYS), np.nan, dtype=np.float64)
    rows: list[tuple[str, int, float]] = []
    for series_index, (unique_id, item_id, store_id) in enumerate(
        items.select("unique_id", "item_id", "store_id").iter_rows()
    ):
        block_shocks = rng.normal(0.0, 0.018, size=(N_DAYS + 27) // 28)
        launch = int(launches[series_index])
        for day in range(launch, N_DAYS + 1):
            block = (day - 1) // 28
            drift = 1.0 + 0.00012 * day
            promotion = 0.90 if day % 91 in range(0, 7) else 1.0
            value = round(
                base_prices[item_id]
                * store_markup[store_id]
                * drift
                * (1.0 + block_shocks[block])
                * promotion,
                2,
            )
            value = max(value, 0.99)
            matrix[series_index, day - 1] = value
            rows.append((unique_id, day, value))

    return (
        pl.DataFrame(
            rows,
            schema={
                "unique_id": pl.String,
                "d": pl.Int16,
                "sell_price": pl.Float64,
            },
            orient="row",
        ),
        matrix,
    )


def write_hierarchy(items: pl.DataFrame, path: Path) -> None:
    """Write the realised 12-level hierarchy declaration."""
    levels: list[dict[str, Any]] = []
    for level, (name, keys_tuple) in enumerate(LEVELS, start=1):
        keys = list(keys_tuple)
        n_series = 1 if not keys else items.select(keys).unique().height
        levels.append({"level": level, "name": name, "keys": keys, "n_series": n_series})
    cardinalities = tuple(level["n_series"] for level in levels)
    if cardinalities != EXPECTED_CARDINALITIES:
        msg = (
            f"synthetic hierarchy cardinalities {cardinalities}, expected {EXPECTED_CARDINALITIES}"
        )
        raise SyntheticFixtureContractError(msg)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# GENERATED by scripts/make_synthetic_retail.py -- do not hand-edit.\n"
        "# Same 12 levels and key order as cfg/hierarchy_m5.yaml; identifiers and rows\n"
        "# are wholly synthetic and freely redistributable.\n"
        + yaml.safe_dump(
            {
                "name": "synthetic-retail-12-level",
                "total_label": "Total",
                "unused_label": "X",
                "levels": levels,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def long_sales(
    items: pl.DataFrame, values: np.ndarray[Any, np.dtype[np.int16]]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return rectangular train and holdout panels with exact pipeline dtypes."""
    unique_ids = items.get_column("unique_id").to_list()
    full = pl.DataFrame(
        {
            "unique_id": pl.Series(np.repeat(unique_ids, N_DAYS), dtype=pl.String),
            "d": pl.Series(np.tile(np.arange(1, N_DAYS + 1), len(unique_ids)), dtype=pl.Int16),
            "y": pl.Series(values.reshape(-1), dtype=pl.Int16),
        }
    )
    return (
        full.filter(pl.col("d") <= N_TRAIN_DAYS),
        full.filter(pl.col("d") > N_TRAIN_DAYS),
    )


def weights_frame(
    items: pl.DataFrame,
    hierarchy_path: Path,
    values: np.ndarray[Any, np.dtype[np.int16]],
    prices: np.ndarray[Any, np.dtype[np.float64]],
) -> pl.DataFrame:
    """Compute M5-shaped evaluation weights from synthetic unit and price arrays."""
    spec = build_spec(items, hierarchy_path)
    s = build_s(spec, items)
    start = N_TRAIN_DAYS - WEIGHT_WINDOW_DAYS
    price_window = np.nan_to_num(prices[:, start:N_TRAIN_DAYS], nan=0.0)
    dollars_bottom = (values[:, start:N_TRAIN_DAYS] * price_window).sum(axis=1)
    dollars_all, weights = compute_weights(s, dollars_bottom, spec)
    return series_frame(spec).with_columns(
        pl.Series("Dollar_Sales", dollars_all, dtype=pl.Float64),
        pl.Series("weight", weights, dtype=pl.Float64),
    )


def write_manifest(
    out: Path,
    seed: int,
    parquets: list[Path],
    values: np.ndarray[Any, np.dtype[np.int16]],
) -> int:
    """Write hashes and enforce the total directory-size budget."""
    manifest_path = out / "MANIFEST.json"
    manifest: dict[str, Any] = {
        "generator": "scripts/make_synthetic_retail.py",
        "seed": seed,
        "contains_m5_data": False,
        "redistribution": "freely redistributable",
        "purpose": "offline tests, CI, fresh-clone verification, and quickstart",
        "dataset_label": "synthetic",
        "results_policy": "refused by scripts/check_results_table.py",
        "shape": {
            "states": 3,
            "stores": 10,
            "categories": 3,
            "departments": 7,
            "items": 20,
            "bottom_series": 200,
            "days": N_DAYS,
            "train_days": N_TRAIN_DAYS,
            "holdout_days": HORIZON,
            "cardinalities": list(EXPECTED_CARDINALITIES),
        },
        "dynamics": {
            "measured_zero_rate": float(np.mean(values == 0)),
            "staggered_launches": True,
            "weekly_seasonality": True,
            "slow_trend": True,
            "persistent_intermittency": True,
        },
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_of(path)}
            for path in parquets
        },
        "total_bytes": 0,
    }
    for _ in range(3):
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        total = sum(path.stat().st_size for path in out.iterdir() if path.is_file())
        if manifest["total_bytes"] == total:
            break
        manifest["total_bytes"] = total
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total = sum(path.stat().st_size for path in out.iterdir() if path.is_file())
    if total >= SIZE_LIMIT_BYTES:
        msg = f"{out} is {total:,} bytes, over the {SIZE_LIMIT_BYTES:,}-byte budget"
        raise SyntheticFixtureTooLargeError(msg)
    return total


def main(argv: list[str] | None = None) -> int:
    """Generate the synthetic Parquet fixture and hierarchy config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--hierarchy-out", default="cfg/hierarchy_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    hierarchy_path = Path(args.hierarchy_out)
    out.mkdir(parents=True, exist_ok=True)
    # Stage 01 derives these from the fixture. A regeneration starts from only the
    # generator-owned contract so MANIFEST hashes and the size budget stay exact.
    for runtime_name in ("weights.parquet", "summing_matrix.npz"):
        (out / runtime_name).unlink(missing_ok=True)

    items = item_dimension()
    values, launches = simulate_demand(items, rng)
    calendar = calendar_frame(rng)
    prices, price_matrix = price_frame(items, launches, rng)
    write_hierarchy(items, hierarchy_path)
    sales, holdout = long_sales(items, values)
    weights = weights_frame(items, hierarchy_path, values, price_matrix)

    frames = {
        "sales_long.parquet": sales,
        "holdout_long.parquet": holdout,
        "prices_daily.parquet": prices,
        "calendar.parquet": calendar,
        "items.parquet": items,
        "weights_evaluation.parquet": weights,
    }
    for name, frame in frames.items():
        frame.write_parquet(out / name, compression="zstd")
    parquets = sorted(out / name for name in frames)
    total = write_manifest(out, args.seed, parquets, values)

    print(f"OK  {out} = {total:,} bytes ({total / SIZE_LIMIT_BYTES:.1%} of budget)")
    print(f"    200 bottom series, 434 total, d_1..d_{N_DAYS}")
    print(f"    zero_rate = {np.mean(values == 0):.4f}")
    print(f"    cardinalities = {list(EXPECTED_CARDINALITIES)}")
    for path in parquets:
        print(f"      {path.name:28s} {path.stat().st_size:>9,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
