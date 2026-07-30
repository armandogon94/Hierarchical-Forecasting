from __future__ import annotations

from scripts.archive_architecture_measurements import partition_measurements


def test_partition_moves_final_architecture_rows_and_deduplicates() -> None:
    historical = {
        "dataset": "m5-full",
        "model": "SeasonalNaive(7)",
        "fold": "holdout",
        "level": 1,
        "reconciler": "none",
        "wrmsse": 0.8,
    }
    measured = {
        **historical,
        "model": "DLinear",
        "seed": 1337,
        "wrmsse": 1.0,
    }
    replacement = {**measured, "wrmsse": 0.9}

    retained, archived = partition_measurements(
        [historical, measured],
        [replacement],
        models={"DLinear"},
        final_seeds={1337},
    )

    assert retained == [historical]
    assert archived == [measured]


def test_partition_preserves_direct_holdout_complete_reconciliation_rows() -> None:
    base = {
        "dataset": "m5-full",
        "model": "LightGBM-Tweedie (direct)",
        "seed": 1337,
        "fold": "holdout",
        "level": 1,
        "reconciler": "none",
        "wrmsse": 0.65,
    }
    complete = {**base, "reconciler": "MinT(ols)", "wrmsse": 0.66}
    unstable = {**base, "reconciler": "MinT(wls_var)", "wrmsse": 0.9}

    retained, archived = partition_measurements(
        [base, complete, unstable],
        [],
        models={"LightGBM-Tweedie (direct)"},
        final_seeds={1337},
    )

    assert retained == []
    assert archived == [complete, base]
