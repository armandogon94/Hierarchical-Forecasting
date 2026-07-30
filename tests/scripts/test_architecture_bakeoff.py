"""The final bakeoff orchestrator isolates every model, seed, and fold process."""

from __future__ import annotations

from pathlib import Path


def test_job_registry_includes_two_controls_and_four_deep_models() -> None:
    from scripts.run_architecture_bakeoff import model_jobs

    jobs = model_jobs()

    assert [job.registry_name for job in jobs] == [
        "SeasonalNaive",
        "LightGBM-Tweedie-direct",
        "DLinear",
        "N-HiTS",
        "PatchTST",
        "MambaSSM",
    ]
    assert jobs[0].published_name == "SeasonalNaive(7)"
    assert jobs[1].published_name == "LightGBM-Tweedie (direct)"
    assert all(job.family for job in jobs)


def test_training_command_is_process_isolated_to_one_seed_and_fold(tmp_path: Path) -> None:
    from scripts.run_architecture_bakeoff import build_training_command, model_jobs

    job = model_jobs()[2]
    run_dir = tmp_path / "runs" / "dlinear" / "seed_2027"
    command = build_training_command(
        job=job,
        config_path="cfg/workflow_m5_full.yaml",
        seed=2027,
        fold_name="fold_3",
        run_dir=run_dir,
    )

    assert command[1] == "04_train_deep.py"
    assert command[command.index("--seed") + 1] == "2027"
    assert command[command.index("--folds") + 1] == "fold_3"
    assert command[command.index("--resume") + 1] == str(run_dir)
    assert command[command.index("--models") + 1] == "DLinear"
    assert command[command.index("--hyperparameters") + 1] == "cfg/deep_best.json"


def test_prepare_run_directory_creates_every_fold_checkpoint(tmp_path: Path) -> None:
    from scripts.run_architecture_bakeoff import prepare_run_directory

    run_dir = tmp_path / "runs" / "mamba" / "seed_1337"
    folds = ["fold_1", "fold_2", "holdout"]
    prepare_run_directory(run_dir, folds)

    assert run_dir.is_dir()
    assert all((run_dir / fold).is_dir() for fold in folds)
