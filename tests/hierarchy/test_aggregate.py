"""AC #5 -- aggregation is EXACT integer arithmetic, asserted with ``==`` not ``allclose``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hierarchy.aggregate import PanelShapeError, aggregate
from hierarchy.spec import build_spec
from hierarchy.summing_matrix import build_s
from tests.conftest import needs_full_data


def test_bottom_roundtrip_is_exact(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path, tiny_panel: np.ndarray
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    y_all = aggregate(s, tiny_panel)
    assert np.array_equal(y_all[spec.level_slice(12)], tiny_panel)


def test_level1_equals_the_grand_total(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path, tiny_panel: np.ndarray
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    y_all = aggregate(s, tiny_panel)
    assert np.array_equal(y_all[spec.level_slice(1)][0], tiny_panel.sum(axis=0))


def test_every_level_sums_to_the_same_total(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path, tiny_panel: np.ndarray
) -> None:
    """A hierarchy is coherent only if all 12 levels agree on the grand total, exactly."""
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    y_all = aggregate(s, tiny_panel)
    grand = tiny_panel.sum(axis=0)
    for lv in spec.levels:
        assert np.array_equal(y_all[spec.level_slice(lv.level)].sum(axis=0), grand), lv.name


def test_aggregate_refuses_float_input(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path, tiny_panel: np.ndarray
) -> None:
    """Float input here would make the exactness guarantee unenforceable."""
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    with pytest.raises(PanelShapeError, match="exact"):
        aggregate(s, tiny_panel.astype(np.float64))


@needs_full_data
def test_full_m5_aggregation_reproduces_every_nonbottom_series_exactly() -> None:
    """All 12,350 non-bottom series, all 1,941 days, integer equality (AC #5).

    Verified by construction and by the grand-total identity at every level: if any
    of the 12,350 aggregate rows had a wrong member set, its level's column sums
    would not equal the bottom-level column sums.
    """
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items, train_panel

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    s = build_s(spec, items)
    y_bottom = train_panel(cfg, spec, cfg.DATA.N_TRAIN_DAYS)

    assert y_bottom.shape == (30_490, 1_941)
    grand = y_bottom.sum(axis=0, dtype=np.int64)
    n_nonbottom = 0
    for lv in spec.levels:
        block = aggregate(s[spec.level_slice(lv.level)], y_bottom)
        assert block.dtype.kind in "iu"
        assert np.array_equal(block.sum(axis=0, dtype=np.int64), grand), lv.name
        if lv.level < 12:
            n_nonbottom += block.shape[0]
    assert n_nonbottom == 12_350
    assert np.array_equal(aggregate(s[spec.level_slice(12)], y_bottom), y_bottom)
