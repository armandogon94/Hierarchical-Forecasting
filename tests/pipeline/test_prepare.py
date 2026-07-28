"""Focused coverage for the DuckDB preparation stage."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from cfg.schema import WorkflowConfig, load_workflow


@pytest.fixture
def prepare_module() -> ModuleType:
    """Load DuckDB only after earlier native model tests have completed."""
    return importlib.import_module("datasets.prepare")


def _write_raw_fixture(raw: Path) -> None:
    raw.mkdir(parents=True)
    (raw / "calendar.csv").write_text(
        "date,wm_yr_wk\n2020-01-01,1\n2020-01-02,1\n2020-01-03,2\n",
        encoding="utf-8",
    )
    (raw / "sales.csv").write_text(
        "item_id,dept_id,cat_id,store_id,state_id,d_1,d_2\n"
        "ITEM_1,DEPT_1,CAT_1,STORE_1,STATE_1,0,2\n"
        "ITEM_2,DEPT_1,CAT_1,STORE_1,STATE_1,1,0\n",
        encoding="utf-8",
    )
    (raw / "holdout.csv").write_text(
        "item_id,dept_id,cat_id,store_id,state_id,d_3\n"
        "ITEM_1,DEPT_1,CAT_1,STORE_1,STATE_1,3\n"
        "ITEM_2,DEPT_1,CAT_1,STORE_1,STATE_1,0\n",
        encoding="utf-8",
    )
    (raw / "sell_prices.csv").write_text(
        "store_id,item_id,wm_yr_wk,sell_price\n"
        "STORE_1,ITEM_1,1,1.5\n"
        "STORE_1,ITEM_1,2,2.0\n"
        "STORE_1,ITEM_2,1,3.5\n"
        "STORE_1,ITEM_2,2,4.0\n",
        encoding="utf-8",
    )


def _tiny_config(tmp_path: Path) -> WorkflowConfig:
    cfg = load_workflow("cfg/workflow_synthetic.yaml")
    raw = tmp_path / "raw"
    interim = tmp_path / "interim"
    data = cfg.DATA.model_copy(
        update={
            "RAW_DIR": str(raw),
            "INTERIM_DIR": str(interim),
            "PROCESSED_DIR": str(tmp_path / "processed"),
            "SALES_FILE": "sales.csv",
            "HOLDOUT_ACTUALS_FILE": "holdout.csv",
            "N_TRAIN_DAYS": 2,
            "DUCKDB_MEMORY_LIMIT": "64MB",
            "DUCKDB_TEMP_DIR": str(tmp_path / "duckdb-temp"),
        }
    )
    backtest = cfg.BACKTEST.model_copy(update={"HORIZON": 1})
    return cfg.model_copy(update={"DATA": data, "BACKTEST": backtest})


def test_connect_applies_resource_settings(tmp_path: Path, prepare_module: ModuleType) -> None:
    prepare = prepare_module
    cfg = _tiny_config(tmp_path)

    con = prepare.connect(cfg)
    try:
        assert Path(cfg.DATA.DUCKDB_TEMP_DIR).is_dir()
        assert con.execute("SELECT current_setting('temp_directory')").fetchone()[0] == str(
            Path(cfg.DATA.DUCKDB_TEMP_DIR)
        )
        insertion_order = con.execute(
            "SELECT current_setting('preserve_insertion_order')"
        ).fetchone()[0]
        assert insertion_order is False
    finally:
        con.close()


def test_writers_materialize_expected_rows(tmp_path: Path, prepare_module: ModuleType) -> None:
    import polars as pl

    prepare = prepare_module
    raw = tmp_path / "raw"
    _write_raw_fixture(raw)
    con = prepare.duckdb.connect()
    try:
        calendar_out = tmp_path / "calendar.parquet"
        items_out = tmp_path / "items.parquet"
        prices_out = tmp_path / "prices.parquet"

        assert prepare.write_calendar(con, raw, calendar_out) == 3
        assert prepare.write_items(con, raw / "sales.csv", items_out) == 2
        assert prepare.write_prices_daily(con, raw, calendar_out, prices_out) == 6

        calendar = pl.read_parquet(calendar_out)
        assert calendar.get_column("d").to_list() == [1, 2, 3]

        items = pl.read_parquet(items_out)
        assert items.get_column("unique_id").to_list() == [
            "ITEM_1_STORE_1",
            "ITEM_2_STORE_1",
        ]
        assert items.columns == [
            "unique_id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
        ]

        prices = pl.read_parquet(prices_out).sort(["unique_id", "d"])
        assert prices.select("unique_id", "d").rows() == [
            ("ITEM_1_STORE_1", 1),
            ("ITEM_1_STORE_1", 2),
            ("ITEM_1_STORE_1", 3),
            ("ITEM_2_STORE_1", 1),
            ("ITEM_2_STORE_1", 2),
            ("ITEM_2_STORE_1", 3),
        ]
        assert prices.get_column("sell_price").dtype == pl.Float64
    finally:
        con.close()


def test_unpivot_sales_returns_measured_statistics(
    tmp_path: Path,
    prepare_module: ModuleType,
) -> None:
    import polars as pl

    prepare = prepare_module
    raw = tmp_path / "raw"
    _write_raw_fixture(raw)
    con = prepare.duckdb.connect()
    try:
        out = tmp_path / "sales_long.parquet"
        stats = prepare.unpivot_sales(
            con,
            raw / "sales.csv",
            out,
            expect_d_range=(1, 2),
        )

        assert stats == {
            "path": str(out),
            "rows": 4,
            "total_units": 3,
            "zero_rate": 0.5,
            "d_min": 1,
            "d_max": 2,
            "n_series": 2,
        }
        assert pl.read_parquet(out).sort(["unique_id", "d"]).rows() == [
            ("ITEM_1_STORE_1", 1, 0),
            ("ITEM_1_STORE_1", 2, 2),
            ("ITEM_2_STORE_1", 1, 1),
            ("ITEM_2_STORE_1", 2, 0),
        ]
    finally:
        con.close()


def test_unpivot_sales_rejects_missing_day_columns(
    tmp_path: Path,
    prepare_module: ModuleType,
) -> None:
    prepare = prepare_module
    sales = tmp_path / "sales.csv"
    sales.write_text(
        "item_id,store_id,value\nITEM_1,STORE_1,1\n",
        encoding="utf-8",
    )
    con = prepare.duckdb.connect()
    try:
        with pytest.raises(ValueError, match=r"has no d_\* columns"):
            prepare.unpivot_sales(con, sales, tmp_path / "out.parquet")
    finally:
        con.close()


def test_unpivot_sales_rejects_wrong_absolute_day_range(
    tmp_path: Path,
    prepare_module: ModuleType,
) -> None:
    prepare = prepare_module
    raw = tmp_path / "raw"
    _write_raw_fixture(raw)
    con = prepare.duckdb.connect()
    try:
        with pytest.raises(
            prepare.DayRangeError,
            match=r"sales.csv covers d_1\.\.d_2, config expects d_2\.\.d_3",
        ):
            prepare.unpivot_sales(
                con,
                raw / "sales.csv",
                tmp_path / "out.parquet",
                expect_d_range=(2, 3),
            )
    finally:
        con.close()


def test_main_builds_separate_training_and_holdout_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prepare_module: ModuleType,
) -> None:
    import polars as pl

    prepare = prepare_module
    cfg = _tiny_config(tmp_path)
    _write_raw_fixture(Path(cfg.DATA.RAW_DIR))
    monkeypatch.setattr(prepare, "load_workflow", lambda _path: cfg)

    assert prepare.main(["-c", "unused.yaml"]) == 0

    interim = Path(cfg.DATA.INTERIM_DIR)
    assert pl.read_parquet(interim / "sales_long.parquet").get_column("d").unique().to_list() == [
        1,
        2,
    ]
    assert pl.read_parquet(interim / "holdout_long.parquet").get_column("d").unique().to_list() == [
        3
    ]
    assert (interim / "calendar.parquet").is_file()
    assert (interim / "items.parquet").is_file()
    assert (interim / "prices_daily.parquet").is_file()

    output = capsys.readouterr().out
    assert "== 00_prepare_data ==" in output
    assert "n_series" in output
    assert "prices_daily" in output


def test_main_skips_existing_training_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepare_module: ModuleType,
) -> None:
    prepare = prepare_module
    cfg = _tiny_config(tmp_path)
    interim = Path(cfg.DATA.INTERIM_DIR)
    interim.mkdir(parents=True)
    (interim / "sales_long.parquet").touch()
    monkeypatch.setattr(prepare, "load_workflow", lambda _path: cfg)

    def unexpected_connect(_cfg: WorkflowConfig) -> Any:
        pytest.fail("connect must not run when the output already exists")

    monkeypatch.setattr(prepare, "connect", unexpected_connect)

    assert prepare.main(["-c", "unused.yaml"]) == 0
