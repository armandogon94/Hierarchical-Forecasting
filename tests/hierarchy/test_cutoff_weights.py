"""Regression coverage for origin-local WRMSSE weights.

Rolling folds must use dollar sales from their own final 28 training days. The
official ``d_1941`` vector remains the parity oracle, but it is not a valid
substitute for earlier origins.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cfg.schema import WorkflowConfig, load_workflow
from hierarchy.build import build_all
from hierarchy.spec import HierarchySpec
from hierarchy.weights import (
    WeightWindowError,
    clear_weights_cache,
    load_weights,
    weights_for_cutoff,
)
from tests.conftest import needs_full_data


def _require_sample_data() -> None:
    required = (
        Path("data/sample/items.parquet"),
        Path("data/sample/sales_long.parquet"),
        Path("data/sample/prices_daily.parquet"),
        Path("data/sample/weights_evaluation.parquet"),
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        pytest.skip(
            "needs the local-only data/sample fixture "
            f"({', '.join(missing)} missing; restore it before running sample integration tests)"
        )


@pytest.fixture(scope="module")
def sample_hierarchy() -> tuple[WorkflowConfig, HierarchySpec, object]:
    """Build and parity-check the local-only M5 sample once for this module."""
    _require_sample_data()
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    spec, s, report = build_all("cfg/workflow_m5_sample.yaml")
    assert report.passed
    return cfg, spec, s


def test_weights_for_two_cutoffs_are_materially_different(sample_hierarchy: tuple) -> None:
    cfg, spec, s = sample_hierarchy
    clear_weights_cache()

    earlier = weights_for_cutoff(cfg, spec, s, 660)
    later = weights_for_cutoff(cfg, spec, s, 688)

    assert float(np.abs(earlier - later).sum()) > 0.0


@needs_full_data
def test_cutoff_1941_weights_are_identical_to_build_all_parity_output() -> None:
    """The refactor must not move the official M5 holdout weight vector by one bit."""
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    clear_weights_cache()
    spec, s, report = build_all("cfg/workflow_m5_full.yaml")
    verified = load_weights(Path(cfg.DATA.PROCESSED_DIR) / "weights.parquet")

    clear_weights_cache()
    cutoff_weights = weights_for_cutoff(cfg, spec, s, 1941)

    assert report.window == (1914, 1941)
    assert np.array_equal(cutoff_weights, verified)


def test_weights_for_cutoff_rejects_window_before_day_one(sample_hierarchy: tuple) -> None:
    cfg, spec, s = sample_hierarchy

    with pytest.raises(WeightWindowError, match="starts before d_1"):
        weights_for_cutoff(cfg, spec, s, cfg.HIERARCHY.WEIGHT_WINDOW_DAYS - 1)


def test_weights_cache_is_explicit_and_clearable(
    sample_hierarchy: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hierarchy.weights as weights_module

    cfg, spec, s = sample_hierarchy
    clear_weights_cache()
    original = weights_module.dollar_sales_bottom
    calls = 0

    def counted_dollar_sales(
        local_cfg: WorkflowConfig,
        local_spec: HierarchySpec,
        cutoff: int,
        window_days: int,
    ) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(local_cfg, local_spec, cutoff, window_days)

    monkeypatch.setattr(weights_module, "dollar_sales_bottom", counted_dollar_sales)
    first = weights_for_cutoff(cfg, spec, s, 660)
    second = weights_for_cutoff(cfg, spec, s, 660)
    assert calls == 1
    assert first is second

    clear_weights_cache()
    third = weights_for_cutoff(cfg, spec, s, 660)
    assert calls == 2
    assert third is not first
