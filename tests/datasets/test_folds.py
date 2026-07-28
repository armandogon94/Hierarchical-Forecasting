"""Folds are index math, so causality can be asserted exhaustively and cheaply."""

from __future__ import annotations

import pytest

from cfg.schema import load_workflow
from datasets.folds import Fold, FoldOrderError, RollingOrigin, assert_no_overlap


def test_the_five_m5_splits_are_the_documented_ones() -> None:
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    folds = RollingOrigin.from_config(cfg).folds()
    assert [f.train_end for f in folds] == [1829, 1857, 1885, 1913, 1941]
    assert [f.name for f in folds] == ["fold_1", "fold_2", "fold_3", "fold_4", "holdout"]
    assert all(f.horizon == 28 for f in folds)


def test_holdout_is_the_exact_m5_private_leaderboard_window() -> None:
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    holdout = RollingOrigin.from_config(cfg).folds()[-1]
    assert holdout.is_holdout
    assert holdout.test_days == list(range(1942, 1970))


@pytest.mark.parametrize("cutoff", [1829, 1857, 1885, 1913, 1941])
def test_max_train_day_is_strictly_before_min_test_day(cutoff: int) -> None:
    """No train day may reach the test window, asserted for all five splits."""
    fold = Fold(name="f", train_end=cutoff, horizon=28)
    fold.validate()
    assert max(fold.train_days) < min(fold.test_days)
    assert max(fold.train_days) == cutoff
    assert min(fold.test_days) == cutoff + 1


def test_rolling_test_windows_are_contiguous_and_non_overlapping() -> None:
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    rolling = [f for f in RollingOrigin.from_config(cfg).folds() if not f.is_holdout]
    seen: set[int] = set()
    for f in rolling:
        days = set(f.test_days)
        assert not (days & seen), f"{f.name} reuses days already tested"
        seen |= days


def test_the_holdout_never_appears_in_a_rolling_test_window() -> None:
    """A holdout that is also a selection fold is not a holdout."""
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    assert_no_overlap(RollingOrigin.from_config(cfg).folds())


def test_an_overlapping_holdout_is_rejected() -> None:
    bad = [
        Fold(name="fold_1", train_end=1913, horizon=28),
        Fold(name="holdout", train_end=1913, horizon=28, is_holdout=True),
    ]
    with pytest.raises(FoldOrderError, match="overlaps"):
        assert_no_overlap(bad)


def test_a_zero_horizon_is_rejected() -> None:
    with pytest.raises(FoldOrderError, match="horizon"):
        Fold(name="f", train_end=100, horizon=0).validate()


def test_folds_module_touches_no_data() -> None:
    """The leak-safety argument is structural: assert it stays structural.

    ``datasets/folds.py`` importing polars/duckdb/numpy would mean it could read
    something, and the "it cannot leak because it holds no data" claim would need a
    different proof.
    """
    import pathlib

    src = pathlib.Path("datasets/folds.py").read_text(encoding="utf-8")
    for banned in ("import polars", "import duckdb", "import numpy", "read_parquet", "scan_"):
        assert banned not in src, f"datasets/folds.py must not reference {banned!r}"
