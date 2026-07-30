"""The Optuna search protocol must be deterministic, resumable, and uncertainty-aware."""

from __future__ import annotations

import math

import optuna

from cfg.model_registry import SearchParameter


def test_suggest_parameter_supports_every_registry_dimension() -> None:
    from scripts.run_deep_search import suggest_parameter

    trial = optuna.trial.FixedTrial(
        {
            "choice": 84,
            "rate": 0.001,
            "layers": 2,
        }
    )

    assert (
        suggest_parameter(
            trial,
            "choice",
            SearchParameter(type="categorical", values=[56, 84]),
        )
        == 84
    )
    assert (
        suggest_parameter(
            trial,
            "rate",
            SearchParameter(type="float", low=0.0001, high=0.003, log=True),
        )
        == 0.001
    )
    assert (
        suggest_parameter(
            trial,
            "layers",
            SearchParameter(type="int", low=1, high=3, step=1),
        )
        == 2
    )


def test_remaining_trials_counts_only_completed_trials() -> None:
    from scripts.run_deep_search import remaining_trials

    study = optuna.create_study(direction="minimize")
    study.add_trial(
        optuna.trial.create_trial(
            value=1.0,
            params={"width": 32},
            distributions={"width": optuna.distributions.CategoricalDistribution([32, 64])},
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.FAIL,
            params={"width": 64},
            distributions={"width": optuna.distributions.CategoricalDistribution([32, 64])},
        )
    )

    assert remaining_trials(study, target_complete=4) == 3


def test_abandoned_running_trial_is_failed_before_resume() -> None:
    from scripts.run_deep_search import mark_abandoned_running_trials

    study = optuna.create_study(direction="minimize")
    abandoned = study.ask()
    assert abandoned.number == 0

    assert mark_abandoned_running_trials(study) == 1
    assert study.trials[0].state == optuna.trial.TrialState.FAIL


def test_gap_is_compared_with_combined_seed_noise() -> None:
    from scripts.run_deep_search import compare_gap_to_seed_noise

    comparison = compare_gap_to_seed_noise(
        winner_mean=0.80,
        winner_seed_std=0.03,
        runner_up_mean=0.82,
        runner_up_seed_std=0.04,
    )

    assert math.isclose(comparison["gap"], 0.02)
    assert math.isclose(comparison["combined_seed_noise"], 0.05)
    assert comparison["lead_exceeds_seed_noise"] is False


def test_completed_trial_rows_rank_every_configuration_with_seed_spread() -> None:
    from scripts.run_deep_search import completed_trial_rows

    study = optuna.create_study(direction="minimize")
    distribution = optuna.distributions.CategoricalDistribution([32, 64])
    study.add_trial(
        optuna.trial.create_trial(
            value=0.90,
            params={"width": 32},
            distributions={"width": distribution},
            user_attrs={
                "seed_scores": [0.88, 0.92],
                "seed_std": 0.0282842712,
                "parameter_count": 100,
                "resolved_compute_device": "cpu",
                "mean_wall_time_s": 1.0,
                "max_peak_rss_gb": 2.0,
            },
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            value=0.80,
            params={"width": 64},
            distributions={"width": distribution},
            user_attrs={
                "seed_scores": [0.79, 0.81],
                "seed_std": 0.0141421356,
                "parameter_count": 200,
                "resolved_compute_device": "cpu",
                "mean_wall_time_s": 1.1,
                "max_peak_rss_gb": 2.1,
            },
        )
    )

    rows = completed_trial_rows(study, model_name="DLinear")

    assert [row["rank"] for row in rows] == [1, 2]
    assert [row["trial_number"] for row in rows] == [1, 0]
    assert rows[0]["mean_wrmsse"] == 0.80
    assert rows[0]["seed_scores"] == [0.79, 0.81]
