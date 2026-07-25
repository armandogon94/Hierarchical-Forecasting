"""AC #3 -- the weight-parity gate. This is the test the whole project rests on.

If it fails, every WRMSSE in the repo is meaningless and no other test result matters.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import needs_full_data

pytestmark = needs_full_data


@pytest.fixture(scope="module")
def parity() -> tuple:
    """Build S, recompute the weights and verify them once for the whole module."""
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items
    from hierarchy.spec import build_spec
    from hierarchy.summing_matrix import build_s
    from hierarchy.weights import compute_weights, dollar_sales_bottom, verify_against_official

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    s = build_s(spec, items)
    cutoff = cfg.DATA.N_TRAIN_DAYS
    window = cfg.HIERARCHY.WEIGHT_WINDOW_DAYS
    ds_bottom = dollar_sales_bottom(cfg, spec, cutoff, window)
    ds_all, weights = compute_weights(s, ds_bottom, spec)
    report = verify_against_official(cfg, spec, weights, ds_all, (cutoff - window + 1, cutoff))
    return cfg, spec, weights, report


def test_all_42840_rows_matched_the_official_file(parity: tuple) -> None:
    _cfg, spec, _w, report = parity
    assert report.n_rows == spec.n_series == 42_840


def test_max_abs_weight_diff_under_1e6(parity: tuple) -> None:
    """max |ours - weights_evaluation.csv| < 1e-6 over ALL 42,840 rows."""
    _cfg, _spec, _w, report = parity
    assert report.max_abs_diff < 1e-6, report.summary()
    assert report.passed


def test_each_level_sums_to_one(parity: tuple) -> None:
    """Sum == 1.0 per level is WHAT MAKES WRMSSE the unweighted mean of 12 scores."""
    _cfg, spec, _w, report = parity
    for lv in spec.levels:
        assert report.level_sums[lv.level] == pytest.approx(1.0, abs=1e-9), lv.name


def test_weights_are_nonnegative_and_sum_to_twelve(parity: tuple) -> None:
    _cfg, _spec, weights, _report = parity
    assert (weights >= 0).all()
    assert float(weights.sum()) == pytest.approx(12.0, abs=1e-9)


def test_the_wrong_weights_file_would_not_pass(parity: tuple) -> None:
    """weights_validation.csv is a DIFFERENT window and must not silently substitute.

    Named in the brief as one of three causes of a falsely good holdout score, so it
    gets an explicit test rather than a comment.
    """
    from hierarchy.weights import verify_against_official

    cfg, spec, weights, _report = parity
    wrong = cfg.model_copy(
        update={"DATA": cfg.DATA.model_copy(update={"WEIGHTS_FILE": "weights_validation.csv"})}
    )
    ds_all = np.zeros(spec.n_series)  # unused by the weight comparison
    report = verify_against_official(wrong, spec, weights, ds_all, (1914, 1941))
    assert not report.passed
    assert report.max_abs_diff > 1e-6


def test_the_wrong_window_would_not_pass() -> None:
    """d_1886..d_1913 gives 3,748,180.05 dollars, not the official 3,900,976.02."""
    from cfg.schema import load_workflow
    from hierarchy.aggregate import load_items
    from hierarchy.spec import build_spec
    from hierarchy.summing_matrix import build_s
    from hierarchy.weights import compute_weights, dollar_sales_bottom, verify_against_official

    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    s = build_s(spec, items)
    ds_bottom = dollar_sales_bottom(cfg, spec, 1913, 28)  # one window too early
    ds_all, weights = compute_weights(s, ds_bottom, spec)
    report = verify_against_official(cfg, spec, weights, ds_all, (1886, 1913))
    assert not report.passed
