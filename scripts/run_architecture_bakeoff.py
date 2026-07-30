#!/usr/bin/env python
"""Run the tracked multi-seed architecture bakeoff in isolated local processes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfg.model_registry import load_model_catalog
from cfg.schema import load_workflow
from datasets.folds import RollingOrigin
from utils.resources import assert_system_memory_headroom


@dataclass(frozen=True, slots=True)
class ModelJob:
    """One process-isolated entrant in the final bakeoff."""

    registry_name: str
    published_name: str
    family: str
    entrypoint: str
    hyperparameters: str | None


def model_jobs() -> list[ModelJob]:
    """The two controls and four new temporal architectures in fixed order."""
    return [
        ModelJob(
            registry_name="SeasonalNaive",
            published_name="SeasonalNaive(7)",
            family="statistical baseline",
            entrypoint="02_backtest_baselines.py",
            hyperparameters=None,
        ),
        ModelJob(
            registry_name="LightGBM-Tweedie-direct",
            published_name="LightGBM-Tweedie (direct)",
            family="gradient boosting",
            entrypoint="03_train_gbm.py",
            hyperparameters="cfg/hp_lightgbm.json",
        ),
        ModelJob(
            registry_name="DLinear",
            published_name="DLinear",
            family="decomposition linear model",
            entrypoint="04_train_deep.py",
            hyperparameters="cfg/deep_best.json",
        ),
        ModelJob(
            registry_name="N-HiTS",
            published_name="N-HiTS",
            family="hierarchical interpolation MLP",
            entrypoint="04_train_deep.py",
            hyperparameters="cfg/deep_best.json",
        ),
        ModelJob(
            registry_name="PatchTST",
            published_name="PatchTST",
            family="patching transformer",
            entrypoint="04_train_deep.py",
            hyperparameters="cfg/deep_best.json",
        ),
        ModelJob(
            registry_name="MambaSSM",
            published_name="MambaSSM",
            family="selective state-space model",
            entrypoint="04_train_deep.py",
            hyperparameters="cfg/deep_best.json",
        ),
    ]


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in value)


def prepare_run_directory(run_dir: Path, fold_names: list[str]) -> None:
    """Create the ignored checkpoint layout consumed by the shared engine."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for fold_name in fold_names:
        (run_dir / fold_name).mkdir(parents=True, exist_ok=True)


def build_training_command(
    *,
    job: ModelJob,
    config_path: str,
    seed: int,
    fold_name: str,
    run_dir: Path,
) -> list[str]:
    """Build one interpreter command for exactly one model, seed, and fold."""
    command = [
        sys.executable,
        job.entrypoint,
        "--config",
        config_path,
        "--models",
        job.registry_name,
        "--seed",
        str(seed),
        "--folds",
        fold_name,
        "--resume",
        str(run_dir),
    ]
    if job.hyperparameters is not None:
        command.extend(["--hyperparameters", job.hyperparameters])
    return command


def _run_checked(command: list[str]) -> None:
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", "/private/tmp/hf-mpl-cache")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    subprocess.run(  # noqa: S603 -- fixed local entrypoints and validated config values
        command,
        check=True,
        env=env,
    )


def run_bakeoff(
    *,
    config_path: str,
    selected_models: set[str] | None = None,
    run_search: bool = True,
) -> None:
    """Run search, final folds, and configured reconciliation with local checkpoints."""
    catalog = load_model_catalog()
    cfg = load_workflow(config_path)
    folds = RollingOrigin.from_config(cfg).folds()
    fold_names = [fold.name for fold in folds]

    if run_search:
        _run_checked(
            [
                sys.executable,
                "scripts/run_deep_search.py",
                "--config",
                config_path,
                "--trials-per-model",
                str(catalog.tracking.n_trials_per_model),
            ]
        )

    jobs = model_jobs()
    if selected_models is not None:
        known = {job.registry_name for job in jobs}
        unknown = sorted(selected_models - known)
        if unknown:
            msg = f"unknown bakeoff model names: {unknown}"
            raise ValueError(msg)
        jobs = [job for job in jobs if job.registry_name in selected_models]

    for job in jobs:
        for seed in catalog.tracking.final_seeds:
            run_dir = (
                Path(cfg.RESULTS.RUNS_DIR)
                / "architecture_bakeoff"
                / _slug(job.registry_name)
                / f"seed_{seed}"
            )
            prepare_run_directory(run_dir, fold_names)
            for fold_name in fold_names:
                assert_system_memory_headroom()
                print(f"training {job.registry_name}, seed {seed}, {fold_name}")
                _run_checked(
                    build_training_command(
                        job=job,
                        config_path=config_path,
                        seed=seed,
                        fold_name=fold_name,
                        run_dir=run_dir,
                    )
                )
            print(f"reconciling {job.registry_name}, seed {seed}")
            _run_checked(
                [
                    sys.executable,
                    "05_reconcile.py",
                    "--config",
                    config_path,
                    "--run",
                    str(run_dir),
                    "--models",
                    job.published_name,
                    "--seed",
                    str(seed),
                    "--shrink-model",
                    "__not_selected__",
                ]
            )
        _run_checked([sys.executable, "scripts/archive_architecture_measurements.py"])


def main(argv: list[str] | None = None) -> int:
    """CLI for the final architecture bakeoff."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    parser.add_argument("--models", default=None, help="comma-separated registry names")
    parser.add_argument("--skip-search", action="store_true")
    args = parser.parse_args(argv)
    selected = (
        None
        if args.models is None
        else {name.strip() for name in args.models.split(",") if name.strip()}
    )
    run_bakeoff(
        config_path=args.config,
        selected_models=selected,
        run_search=not args.skip_search,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
