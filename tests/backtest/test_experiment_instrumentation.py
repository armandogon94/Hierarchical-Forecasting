"""Multi-seed rows and model-cost metadata must survive publication."""

from __future__ import annotations

import pytest

from backtest.engine import COMPUTE_KEY, METRIC_KEY, _merge, compute_row, select_folds
from cfg.schema import load_workflow
from datasets.folds import Fold
from models.baselines import SeasonalNaive
from models.gbm import LightGBMDirect


def test_metric_merge_keeps_two_seeds_for_the_same_fold() -> None:
    common = {
        "dataset": "m5-full",
        "model": "DLinear",
        "reconciler": "none",
        "fold": "fold_1",
        "level": 1,
    }
    first = {**common, "seed": 1337, "wrmsse": 0.8}
    second = {**common, "seed": 2027, "wrmsse": 0.9}

    assert _merge([first], [second], METRIC_KEY) == [first, second]


def test_compute_merge_keeps_two_seeds_for_the_same_fold() -> None:
    common = {
        "dataset": "m5-full",
        "model": "DLinear",
        "fold": "fold_1",
    }
    first = {**common, "seed": 1337, "fit_s": 1.0}
    second = {**common, "seed": 2027, "fit_s": 1.1}

    assert _merge([first], [second], COMPUTE_KEY) == [first, second]


def test_compute_row_records_cost_and_implementation_metadata() -> None:
    cfg = load_workflow("cfg/workflow_m5_sample.yaml")
    row = compute_row(
        model="DLinear",
        fold=Fold(name="fold_1", train_end=660, horizon=28),
        fit_s=1.25,
        predict_s=0.25,
        peak_rss_gb=2.5,
        device="cpu",
        cfg=cfg,
        sha="test-sha",
        parameter_count=3192,
        family="decomposition linear model",
        library="neuralforecast 3.2.0",
        implementation_note="maintained implementation",
    )

    assert row["seed"] == cfg.SEED
    assert row["parameter_count"] == 3192
    assert row["family"] == "decomposition linear model"
    assert row["library"] == "neuralforecast 3.2.0"
    assert row["implementation_note"] == "maintained implementation"


def test_statistical_baseline_declares_zero_trainable_parameters() -> None:
    model = SeasonalNaive(seed=1337)
    assert model.parameter_count == 0
    assert model.family == "statistical baseline"


def test_lightgbm_parameter_count_is_the_exact_leaf_value_count() -> None:
    class _Booster:
        @staticmethod
        def dump_model() -> dict[str, object]:
            return {"tree_info": [{"num_leaves": 3}, {"num_leaves": 5}]}

    model = LightGBMDirect(seed=1337)
    model._booster = _Booster()

    assert model.parameter_count == 8


def test_select_folds_keeps_requested_order_and_rejects_unknown_names() -> None:
    folds = [
        Fold(name="fold_1", train_end=1829, horizon=28),
        Fold(name="fold_2", train_end=1857, horizon=28),
    ]

    assert select_folds(folds, {"fold_2"}) == [folds[1]]
    with pytest.raises(ValueError, match="unknown fold"):
        select_folds(folds, {"fold_3"})
