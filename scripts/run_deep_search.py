#!/usr/bin/env python
"""Run the resumable full-panel Optuna search and export its local MLflow summary."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import optuna

from backtest.scoring import ScoringContext, build_context
from cfg.model_registry import ModelCatalog, SearchParameter, load_model_catalog
from cfg.schema import WorkflowConfig, load_workflow
from datasets.folds import Fold
from hierarchy.build import build_all
from hierarchy.weights import weights_for_cutoff
from models.registry import create_model, load_all_models
from utils.resources import ResourceMonitor, assert_system_memory_headroom
from utils.run_meta import git_sha, library_versions
from utils.tracking import local_optuna_uri, tracked_run


def suggest_parameter(
    trial: optuna.Trial,
    name: str,
    dimension: SearchParameter,
) -> Any:
    """Resolve one registry search dimension through Optuna."""
    if dimension.type == "categorical":
        assert dimension.values is not None
        return trial.suggest_categorical(name, dimension.values)
    if dimension.type == "float":
        assert dimension.low is not None
        assert dimension.high is not None
        return trial.suggest_float(
            name,
            float(dimension.low),
            float(dimension.high),
            log=dimension.log,
            step=None if dimension.step is None else float(dimension.step),
        )
    assert dimension.low is not None
    assert dimension.high is not None
    return trial.suggest_int(
        name,
        int(dimension.low),
        int(dimension.high),
        log=dimension.log,
        step=1 if dimension.step is None else int(dimension.step),
    )


def remaining_trials(study: optuna.Study, target_complete: int) -> int:
    """Number of additional trials needed to reach the requested completed total."""
    completed = sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.get_trials())
    return max(target_complete - completed, 0)


def mark_abandoned_running_trials(study: optuna.Study) -> int:
    """Fail stale RUNNING rows left by an interrupted one-process search."""
    running = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.RUNNING
    ]
    for trial in running:
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    return len(running)


def compare_gap_to_seed_noise(
    *,
    winner_mean: float,
    winner_seed_std: float,
    runner_up_mean: float,
    runner_up_seed_std: float,
) -> dict[str, float | bool]:
    """Compare the observed score gap with independent combined seed spread."""
    gap = runner_up_mean - winner_mean
    combined = math.sqrt(winner_seed_std**2 + runner_up_seed_std**2)
    return {
        "gap": gap,
        "combined_seed_noise": combined,
        "lead_exceeds_seed_noise": gap > combined,
    }


def completed_trial_rows(
    study: optuna.Study,
    *,
    model_name: str,
) -> list[dict[str, Any]]:
    """Rank every completed configuration by mean tuning WRMSSE."""
    completed = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    completed.sort(key=lambda trial: (float(trial.value), trial.number))
    return [
        {
            "rank": rank,
            "model": model_name,
            "trial_number": trial.number,
            "mean_wrmsse": float(trial.value),
            "seed_std": float(trial.user_attrs["seed_std"]),
            "seed_scores": list(trial.user_attrs["seed_scores"]),
            "params": dict(trial.params),
            "parameter_count": int(trial.user_attrs["parameter_count"]),
            "resolved_compute_device": str(trial.user_attrs["resolved_compute_device"]),
            "mean_wall_time_s": float(trial.user_attrs["mean_wall_time_s"]),
            "max_peak_rss_gb": float(trial.user_attrs["max_peak_rss_gb"]),
        }
        for rank, trial in enumerate(completed, start=1)
    ]


def _tuning_context(
    cfg: WorkflowConfig,
    config_path: str,
    *,
    cutoff: int,
    horizon: int,
) -> tuple[Any, ScoringContext]:
    spec, summing_matrix, _ = build_all(config_path)
    fold = Fold(name="tuning", train_end=cutoff, horizon=horizon)
    weights = weights_for_cutoff(cfg, spec, summing_matrix, cutoff)
    return summing_matrix, build_context(cfg, spec, summing_matrix, weights, fold)


def _objective(
    *,
    model_name: str,
    catalog: ModelCatalog,
    cfg: WorkflowConfig,
    summing_matrix: Any,
    context: ScoringContext,
    versions: dict[str, str],
) -> Any:
    specification = catalog.models[model_name]

    def objective(trial: optuna.Trial) -> float:
        from models.deep import DeepForecaster

        suggested = {
            name: suggest_parameter(trial, name, dimension)
            for name, dimension in specification.search_space.items()
        }
        scores: list[float] = []
        wall_times: list[float] = []
        peak_rss: list[float] = []
        parameter_counts: set[int] = set()
        devices: set[str] = set()

        for seed in catalog.tracking.search_seeds:
            assert_system_memory_headroom()
            model = create_model(model_name, hp=suggested, seed=seed)
            assert isinstance(model, DeepForecaster)
            try:
                with tracked_run(
                    path=catalog.tracking.mlflow_dir,
                    experiment_name=catalog.tracking.experiment_name,
                    run_name=f"search-{model_name}-trial-{trial.number}-seed-{seed}",
                    params={
                        "purpose": "optuna-search",
                        "optuna_trial": trial.number,
                        "workflow": cfg.model_dump(mode="json"),
                        "model": model.resolved_params,
                        "model_name": model.name,
                        "family": model.family,
                        "library": model.library,
                        "implementation_note": model.implementation_note,
                        "seed": seed,
                        "tuning_cutoff": catalog.tracking.tuning_cutoff,
                        "tuning_horizon": catalog.tracking.tuning_horizon,
                        "resolved_compute_device": model.device,
                        "git_sha": git_sha(),
                        "libraries": versions,
                    },
                ) as mlflow:
                    with ResourceMonitor(
                        ceiling_gb=cfg.RECONCILIATION.MEMORY_CEILING_GB
                    ) as monitor:
                        fit_started = time.perf_counter()
                        model.fit(context.y_train_bottom, context.fold.train_end)
                        fit_s = time.perf_counter() - fit_started
                        predict_started = time.perf_counter()
                        forecast = model.predict(context.fold.horizon)
                        predict_s = time.perf_counter() - predict_started

                    saved = forecast.astype(np.float32)
                    forecast_all = summing_matrix.astype(np.float64) @ saved.astype(np.float64)
                    result = context.score(forecast_all)
                    score = float(result.wrmsse)
                    wall_s = fit_s + predict_s
                    scores.append(score)
                    wall_times.append(wall_s)
                    peak_rss.append(monitor.peak_rss_gb)
                    parameter_counts.add(model.parameter_count)
                    devices.add(model.device)
                    mlflow.log_param("parameter_count", model.parameter_count)
                    mlflow.log_metrics(
                        {
                            "wrmsse": score,
                            "fit_s": fit_s,
                            "predict_s": predict_s,
                            "wall_time_s": wall_s,
                            "peak_rss_gb": monitor.peak_rss_gb,
                            "parameter_count": float(model.parameter_count),
                            **{
                                f"level_{level}_weighted_rmsse": value
                                for level, value in result.per_level.items()
                            },
                        }
                    )
            finally:
                model.release()
                gc.collect()

        if len(parameter_counts) != 1:
            msg = f"{model_name} parameter count changed across search seeds"
            raise RuntimeError(msg)
        if len(devices) != 1:
            msg = f"{model_name} resolved to different devices across search seeds"
            raise RuntimeError(msg)
        seed_std = statistics.stdev(scores)
        trial.set_user_attr("seed_scores", scores)
        trial.set_user_attr("seed_std", seed_std)
        trial.set_user_attr("parameter_count", next(iter(parameter_counts)))
        trial.set_user_attr("resolved_compute_device", next(iter(devices)))
        trial.set_user_attr("mean_wall_time_s", statistics.mean(wall_times))
        trial.set_user_attr("max_peak_rss_gb", max(peak_rss))
        return statistics.mean(scores)

    return objective


def _importance(study: optuna.Study) -> dict[str, float]:
    """Compute parameter importance through Optuna's own evaluator."""
    try:
        values = optuna.importance.get_param_importances(study)
    except (RuntimeError, ValueError, ZeroDivisionError):
        return {}
    return {name: float(value) for name, value in values.items()}


def _load_or_create_study(
    *,
    study_name: str,
    storage: str,
) -> optuna.Study:
    """Resume with a deterministic sampler offset beyond prior trial proposals."""
    try:
        existing = optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        return optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=1337),
        )
    return optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=optuna.samplers.TPESampler(seed=1337 + len(existing.trials)),
    )


def export_search_summary(
    *,
    catalog: ModelCatalog,
    studies: dict[str, optuna.Study],
    summary_path: Path,
    best_config_path: Path,
) -> dict[str, Any]:
    """Export every ranked configuration and each model's full winning config."""
    models: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    best_config: dict[str, dict[str, Any]] = {}

    for model_name, study in studies.items():
        rows = completed_trial_rows(study, model_name=model_name)
        if not rows:
            msg = f"{model_name} has no completed Optuna trial to export"
            raise RuntimeError(msg)
        all_rows.extend(rows)
        best_config[model_name] = {
            **catalog.models[model_name].training,
            **rows[0]["params"],
        }
        comparison = (
            None
            if len(rows) < 2
            else compare_gap_to_seed_noise(
                winner_mean=rows[0]["mean_wrmsse"],
                winner_seed_std=rows[0]["seed_std"],
                runner_up_mean=rows[1]["mean_wrmsse"],
                runner_up_seed_std=rows[1]["seed_std"],
            )
        )
        importance = _importance(study)
        models[model_name] = {
            "library": (
                f"{catalog.models[model_name].library} {catalog.models[model_name].version}"
            ),
            "implementation_note": catalog.models[model_name].implementation_note,
            "n_completed_trials": len(rows),
            "parameter_importance": importance,
            "most_important_parameter": next(iter(importance), None),
            "winner_vs_runner_up": comparison,
            "trials": rows,
            "best_resolved_parameters": best_config[model_name],
        }

    all_rows.sort(key=lambda row: (row["mean_wrmsse"], row["model"], row["trial_number"]))
    for rank, row in enumerate(all_rows, start=1):
        row["overall_rank"] = rank
    overall_comparison = (
        None
        if len(all_rows) < 2
        else compare_gap_to_seed_noise(
            winner_mean=all_rows[0]["mean_wrmsse"],
            winner_seed_std=all_rows[0]["seed_std"],
            runner_up_mean=all_rows[1]["mean_wrmsse"],
            runner_up_seed_std=all_rows[1]["seed_std"],
        )
    )
    payload = {
        "schema_version": 1,
        "generated_from": catalog.tracking.optuna_db.as_posix(),
        "objective": "mean full-hierarchy WRMSSE across search seeds",
        "tuning_cutoff": catalog.tracking.tuning_cutoff,
        "tuning_horizon": catalog.tracking.tuning_horizon,
        "search_seeds": catalog.tracking.search_seeds,
        "models": models,
        "all_configurations": all_rows,
        "overall_winner_vs_runner_up": overall_comparison,
        "best_configuration_by_model": best_config,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    best_config_path.write_text(
        json.dumps(best_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def run_search(
    *,
    config_path: str,
    model_names: list[str],
    trials_per_model: int,
    summary_path: Path,
    best_config_path: Path,
) -> dict[str, Any]:
    """Run or resume each model study, then export deterministic summaries."""
    cfg = load_workflow(config_path)
    catalog = load_model_catalog()
    unknown = sorted(set(model_names) - set(catalog.models))
    if unknown:
        msg = f"unknown deep model names: {unknown}"
        raise ValueError(msg)
    load_all_models(include_deep=True)
    summing_matrix, context = _tuning_context(
        cfg,
        config_path,
        cutoff=catalog.tracking.tuning_cutoff,
        horizon=catalog.tracking.tuning_horizon,
    )
    storage = local_optuna_uri(catalog.tracking.optuna_db)
    versions = library_versions()
    studies: dict[str, optuna.Study] = {}
    for model_name in model_names:
        study = _load_or_create_study(
            study_name=f"deep-bakeoff-{model_name.lower().replace('-', '-')}",
            storage=storage,
        )
        mark_abandoned_running_trials(study)
        remaining = remaining_trials(study, trials_per_model)
        if remaining:
            study.optimize(
                _objective(
                    model_name=model_name,
                    catalog=catalog,
                    cfg=cfg,
                    summing_matrix=summing_matrix,
                    context=context,
                    versions=versions,
                ),
                n_trials=remaining,
                n_jobs=1,
                gc_after_trial=True,
            )
        studies[model_name] = study
    return export_search_summary(
        catalog=catalog,
        studies=studies,
        summary_path=summary_path,
        best_config_path=best_config_path,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI for the resumable Optuna search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    parser.add_argument("--models", default=None, help="comma-separated deep model names")
    parser.add_argument("--trials-per-model", type=int, default=None)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("reports/deep_search_leaderboard.json"),
    )
    parser.add_argument(
        "--best-config",
        type=Path,
        default=Path("cfg/deep_best.json"),
    )
    args = parser.parse_args(argv)
    catalog = load_model_catalog()
    names = (
        list(catalog.models)
        if args.models is None
        else [name.strip() for name in args.models.split(",") if name.strip()]
    )
    trials = args.trials_per_model or catalog.tracking.n_trials_per_model
    if trials < 2:
        parser.error("--trials-per-model must be at least 2")
    payload = run_search(
        config_path=args.config,
        model_names=names,
        trials_per_model=trials,
        summary_path=args.summary,
        best_config_path=args.best_config,
    )
    winner = payload["all_configurations"][0]
    print(
        f"search complete: {winner['model']} trial {winner['trial_number']} "
        f"mean WRMSSE {winner['mean_wrmsse']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
