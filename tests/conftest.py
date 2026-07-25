"""Shared fixtures.

The tiny hierarchy (2 states x 2 stores-per-state x 6 items x 120 days = 24 bottom
series) is small enough that WRMSSE can be worked out by hand, which is the only way
to test a metric without testing it against itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_DATA_DIR = REPO_ROOT / "data" / "raw" / "m5"
FULL_INTERIM_DIR = REPO_ROOT / "data" / "interim"

N_TINY_DAYS = 120


def _requires_full_data() -> bool:
    return (FULL_DATA_DIR / "weights_evaluation.csv").is_file() and (
        FULL_INTERIM_DIR / "sales_long.parquet"
    ).is_file()


needs_full_data = pytest.mark.skipif(
    not _requires_full_data(),
    reason="needs data/raw/m5/ + data/interim/ (run: make data). Skipped, never silently passed.",
)


@pytest.fixture(scope="session")
def tiny_items() -> pl.DataFrame:
    """24 bottom series: 6 items x 4 stores across 2 states, 2 categories, 2 departments."""
    rows = []
    for state, stores in (("CA", ("CA_1", "CA_2")), ("TX", ("TX_1", "TX_2"))):
        for store in stores:
            for i in range(6):
                cat = "FOODS" if i < 3 else "HOBBIES"
                dept = f"{cat}_{1 if i % 3 == 0 else 2}"
                item = f"{cat}_{i + 1:03d}"
                rows.append(
                    {
                        "unique_id": f"{item}_{store}",
                        "item_id": item,
                        "dept_id": dept,
                        "cat_id": cat,
                        "store_id": store,
                        "state_id": state,
                    }
                )
    return pl.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_hierarchy_file(tiny_items: pl.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hierarchy YAML whose declared cardinalities match the tiny fixture.

    The declared counts are DERIVED here on purpose: this fixture exists to exercise
    the machinery, while the real cardinality assertions live in the full-data tests
    where the numbers come from Walmart rather than from us.
    """
    key_sets: list[tuple[str, list[str]]] = [
        ("Total", []),
        ("State", ["state_id"]),
        ("Store", ["store_id"]),
        ("Category", ["cat_id"]),
        ("Department", ["dept_id"]),
        ("State x Category", ["state_id", "cat_id"]),
        ("State x Department", ["state_id", "dept_id"]),
        ("Store x Category", ["store_id", "cat_id"]),
        ("Store x Department", ["store_id", "dept_id"]),
        ("Item", ["item_id"]),
        ("State x Item", ["state_id", "item_id"]),
        ("Item x Store", ["item_id", "store_id"]),
    ]
    levels = []
    for i, (name, keys) in enumerate(key_sets, start=1):
        n = 1 if not keys else tiny_items.select(keys).unique().height
        levels.append({"level": i, "name": name, "keys": keys, "n_series": n})

    path = tmp_path_factory.mktemp("cfg") / "hierarchy_tiny.yaml"
    path.write_text(
        yaml.safe_dump(
            {"name": "tiny", "total_label": "Total", "unused_label": "X", "levels": levels},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="session")
def tiny_panel(tiny_items: pl.DataFrame) -> np.ndarray:
    """``(24, 120)`` int32 bottom panel with intermittency and staggered launches.

    Seeded: the same fixture every run, so a failure is a code change, not luck.
    """
    rng = np.random.default_rng(1337)
    n = tiny_items.height
    y = rng.poisson(lam=1.2, size=(n, N_TINY_DAYS)).astype(np.int32)
    y[rng.random(y.shape) < 0.55] = 0  # push toward the M5-like 68% zero rate
    for i in range(0, n, 4):  # every 4th series launches late
        y[i, : 20 + i] = 0
    return y
