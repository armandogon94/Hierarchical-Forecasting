"""AC #8 -- the leakage sentinel. The test that makes every other number believable."""

from __future__ import annotations

import numpy as np
import pytest

from backtest.leakage import (
    SENTINEL,
    LeakageDetectedError,
    compare_frames,
    inject_sentinel,
)
from cfg.schema import load_workflow
from datasets.folds import RollingOrigin
from features.lags import CutoffViolationError, assert_within_cutoff
from tests.conftest import needs_full_data

CUTOFFS = [1829, 1857, 1885, 1913, 1941]


def test_inject_sentinel_only_touches_post_cutoff_days() -> None:
    y = np.ones((4, 100), dtype=np.int32)
    spiked = inject_sentinel(y, cutoff=60)
    assert np.array_equal(spiked[:, :60], y[:, :60])
    assert (spiked[:, 60:] == SENTINEL).all()


def test_assert_within_cutoff_rejects_future_columns() -> None:
    """The runtime half of the guarantee."""
    y = np.zeros((3, 50), dtype=np.float32)
    assert_within_cutoff(y, 50)  # exactly at the cutoff is fine
    with pytest.raises(CutoffViolationError, match="future"):
        assert_within_cutoff(y, 40)


def test_compare_frames_detects_a_planted_difference() -> None:
    """A leak detector that cannot detect a leak is worse than none."""
    a = np.zeros((5, 3), dtype=np.float32)
    b = a.copy()
    b[0, 1] = 1.0
    assert compare_frames(a, b, ("x", "y", "z")) == ["y"]
    assert compare_frames(a, a, ("x", "y", "z")) == []


def test_compare_frames_treats_matching_nans_as_equal() -> None:
    """sell_price is nan where a product was not on sale; that is not a difference."""
    a = np.array([[np.nan, 1.0]], dtype=np.float32)
    assert compare_frames(a, a.copy(), ("p", "q")) == []


@needs_full_data
@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_every_feature_column_is_bit_identical_under_the_sentinel(cutoff: int) -> None:
    """Spike every post-cutoff day to 1e6, rebuild, assert nothing moved.

    Run for all five splits including the holdout cutoff, because a leak that only
    appears at one origin is still a leak.
    """
    from backtest.leakage import assert_no_leakage
    from hierarchy.aggregate import load_items, train_panel
    from hierarchy.spec import build_spec

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    y = train_panel(cfg, spec, cfg.DATA.N_TRAIN_DAYS)

    n_cols = assert_no_leakage(cfg, items, spec.bottom_ids, y, cutoff, cfg.BACKTEST.HORIZON)
    assert n_cols >= 25, f"only {n_cols} feature columns verified -- did the frame shrink?"


@needs_full_data
def test_the_sentinel_would_catch_a_deliberately_leaky_feature() -> None:
    """Prove the detector bites: a feature that reads d_{cutoff+1} must be caught.

    Without this, a passing leakage test is indistinguishable from a test that
    silently compares nothing.
    """
    from hierarchy.aggregate import load_items, train_panel
    from hierarchy.spec import build_spec

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    y = train_panel(cfg, spec, cfg.DATA.N_TRAIN_DAYS)
    cutoff = 1913

    def leaky(panel: np.ndarray) -> np.ndarray:
        """The bug we are guarding against: read one day PAST the cutoff."""
        return panel[:, cutoff].astype(np.float32).reshape(-1, 1)

    clean = leaky(y)
    spiked = leaky(inject_sentinel(y, cutoff))
    assert compare_frames(clean, spiked, ("tomorrow",)) == ["tomorrow"]


@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_train_and_test_windows_never_touch(cutoff: int) -> None:
    """AC #8, second half, restated at the fold level for all five splits."""
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    fold = next(f for f in RollingOrigin.from_config(cfg).folds() if f.train_end == cutoff)
    assert max(fold.train_days) < min(fold.test_days)


def test_leakage_error_is_raised_not_returned() -> None:
    with pytest.raises(LeakageDetectedError):
        compare_frames(np.zeros((2, 2)), np.zeros((3, 2)), ("a", "b"))
