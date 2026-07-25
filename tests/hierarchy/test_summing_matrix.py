"""AC #4 -- S stays sparse, has exactly 12 x n_bottom non-zeros, and never densifies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from hierarchy.spec import EXPECTED_CARDINALITIES, N_SERIES_TOTAL, build_spec
from hierarchy.summing_matrix import SummingMatrixError, build_s, validate_s
from tests.conftest import needs_full_data


def test_s_is_sparse_and_never_ndarray(tiny_items: pl.DataFrame, tiny_hierarchy_file: Path) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    assert sp.issparse(s)
    assert not isinstance(s, np.ndarray)


def test_nnz_is_exactly_levels_times_bottom(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path
) -> None:
    """Structural invariant: every bottom series belongs to exactly one series per level."""
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    assert s.nnz == 12 * spec.n_bottom == 12 * 24


def test_s_is_a_binary_incidence_matrix(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path
) -> None:
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    assert set(np.unique(s.data).tolist()) == {1}


def test_validate_rejects_a_dense_matrix(
    tiny_items: pl.DataFrame, tiny_hierarchy_file: Path
) -> None:
    """Densifying anywhere must fail the suite, not merely be discouraged."""
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    with pytest.raises(SummingMatrixError, match="sparse"):
        validate_s(s.toarray(), spec)  # type: ignore[arg-type]


def test_bottom_block_is_the_identity(tiny_items: pl.DataFrame, tiny_hierarchy_file: Path) -> None:
    """Level 12 rows of S must be an identity block, or forecasts misalign with actuals."""
    spec = build_spec(tiny_items, tiny_hierarchy_file)
    s = build_s(spec, tiny_items)
    bottom = s[spec.level_slice(12)]
    assert (bottom.toarray() == np.eye(spec.n_bottom, dtype=np.int32)).all()


@needs_full_data
def test_full_m5_shape_nnz_and_memory() -> None:
    """The real numbers: 42,840 x 30,490, nnz 365,880, data under 10 MB."""
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    s = build_s(spec, items)

    assert s.shape == (N_SERIES_TOTAL, 30_490)
    assert s.nnz == 365_880 == 12 * 30_490
    assert s.data.nbytes < 10 * 1024**2
    assert spec.cardinalities == EXPECTED_CARDINALITIES


@needs_full_data
@pytest.mark.parametrize(("level", "expected"), list(enumerate(EXPECTED_CARDINALITIES, start=1)))
def test_each_level_cardinality_individually(level: int, expected: int) -> None:
    """AC #2 -- asserted per level. The total 42,840 can be right while two levels swap."""
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    spec = build_spec(load_items(cfg), cfg.HIERARCHY.SPEC_FILE)
    assert spec.cardinalities[level - 1] == expected
