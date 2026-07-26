"""Contract tests for the redistributable offline retail fixture."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from cfg.schema import load_hierarchy_config

EXPECTED_FILES = {
    "MANIFEST.json",
    "calendar.parquet",
    "holdout_long.parquet",
    "items.parquet",
    "prices_daily.parquet",
    "sales_long.parquet",
    "weights_evaluation.parquet",
}


@pytest.fixture(scope="module")
def generated_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    root = tmp_path_factory.mktemp("synthetic")
    out = root / "data"
    hierarchy = root / "hierarchy.yaml"
    result = subprocess.run(  # noqa: S603 -- fixed local script and interpreter, no shell.
        [
            sys.executable,
            "scripts/make_synthetic_retail.py",
            "--out",
            str(out),
            "--hierarchy-out",
            str(hierarchy),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return out, hierarchy, result.stdout + result.stderr


def test_generator_succeeds_with_exact_file_contract(
    generated_fixture: tuple[Path, Path, str],
) -> None:
    out, hierarchy, output = generated_fixture
    assert "Traceback" not in output
    assert out.is_dir(), output
    assert hierarchy.is_file(), output
    assert {path.name for path in out.iterdir()} == EXPECTED_FILES


def test_generated_schemas_match_pipeline_contract(
    generated_fixture: tuple[Path, Path, str],
) -> None:
    out, _, _ = generated_fixture
    assert pl.read_parquet_schema(out / "sales_long.parquet") == {
        "unique_id": pl.String,
        "d": pl.Int16,
        "y": pl.Int16,
    }
    assert pl.read_parquet_schema(out / "holdout_long.parquet") == {
        "unique_id": pl.String,
        "d": pl.Int16,
        "y": pl.Int16,
    }
    assert pl.read_parquet_schema(out / "prices_daily.parquet") == {
        "unique_id": pl.String,
        "d": pl.Int16,
        "sell_price": pl.Float64,
    }
    assert pl.read_parquet_schema(out / "items.parquet") == {
        "unique_id": pl.String,
        "item_id": pl.String,
        "dept_id": pl.String,
        "cat_id": pl.String,
        "store_id": pl.String,
        "state_id": pl.String,
    }
    assert pl.read_parquet_schema(out / "calendar.parquet") == {
        "d": pl.Int32,
        "date": pl.Date,
        "wm_yr_wk": pl.Int64,
        "weekday": pl.String,
        "wday": pl.Int64,
        "month": pl.Int64,
        "year": pl.Int64,
        "event_name_1": pl.String,
        "event_type_1": pl.String,
        "event_name_2": pl.String,
        "event_type_2": pl.String,
        "snap_CA": pl.Int64,
        "snap_TX": pl.Int64,
        "snap_WI": pl.Int64,
    }
    assert pl.read_parquet_schema(out / "weights_evaluation.parquet") == {
        "row": pl.Int64,
        "Level_id": pl.String,
        "level": pl.Int64,
        "Agg_Level_1": pl.String,
        "Agg_Level_2": pl.String,
        "Dollar_Sales": pl.Float64,
        "weight": pl.Float64,
    }


def test_generated_shape_names_dynamics_and_budget(
    generated_fixture: tuple[Path, Path, str],
) -> None:
    out, hierarchy_path, _ = generated_fixture
    sales = pl.read_parquet(out / "sales_long.parquet")
    holdout = pl.read_parquet(out / "holdout_long.parquet")
    items = pl.read_parquet(out / "items.parquet")
    hierarchy = load_hierarchy_config(hierarchy_path)

    assert sales.shape == (200 * 772, 3)
    assert holdout.shape == (200 * 28, 3)
    assert items.height == 200
    assert items.get_column("unique_id").n_unique() == 200
    assert items.get_column("state_id").unique().sort().to_list() == ["SYN_A", "SYN_B", "SYN_C"]
    assert items.get_column("store_id").n_unique() == 10
    assert items.get_column("cat_id").n_unique() == 3
    assert items.get_column("dept_id").n_unique() == 7
    assert items.get_column("item_id").n_unique() == 20
    assert not any(
        value.startswith(("CA_", "TX_", "WI_", "HOBBIES_", "HOUSEHOLD_", "FOODS_"))
        for value in items.get_column("unique_id")
    )
    assert [level.n_series for level in hierarchy.levels] == [
        1,
        3,
        10,
        3,
        7,
        9,
        21,
        30,
        70,
        20,
        60,
        200,
    ]

    zero_rate = sales.get_column("y").eq(0).mean()
    assert 0.60 <= zero_rate <= 0.70
    first_sales = (
        sales.filter(pl.col("y") > 0).group_by("unique_id").agg(pl.col("d").min().alias("first_d"))
    )
    assert first_sales.get_column("first_d").max() > 100
    assert first_sales.get_column("first_d").min() <= 7

    total_bytes = sum(path.stat().st_size for path in out.iterdir() if path.is_file())
    assert total_bytes < 1_000_000


def test_manifest_and_weights_state_the_truth(
    generated_fixture: tuple[Path, Path, str],
) -> None:
    out, _, _ = generated_fixture
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["generator"] == "scripts/make_synthetic_retail.py"
    assert manifest["seed"] == 1337
    assert manifest["contains_m5_data"] is False
    assert manifest["redistribution"] == "freely redistributable"
    assert manifest["dataset_label"] == "synthetic"
    assert manifest["results_policy"] == "refused by scripts/check_results_table.py"

    weights = pl.read_parquet(out / "weights_evaluation.parquet")
    level_sums = weights.group_by("level").agg(pl.col("weight").sum()).sort("level")
    assert level_sums.get_column("weight").to_list() == pytest.approx([1.0] * 12, abs=1e-12)
