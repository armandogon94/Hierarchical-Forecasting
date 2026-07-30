"""Local tracking must be account-free, resumable, and confined to ignored paths."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mlflow
import pytest


def test_local_mlflow_uri_is_a_file_uri(tmp_path: Path) -> None:
    from utils.tracking import local_mlflow_uri

    uri = local_mlflow_uri(tmp_path / "mlruns")
    assert uri.startswith("file:")
    assert "mlruns" in uri


def test_local_optuna_uri_is_sqlite(tmp_path: Path) -> None:
    from utils.tracking import local_optuna_uri

    uri = local_optuna_uri(tmp_path / "optuna.db")
    assert uri.startswith("sqlite:///")
    assert uri.endswith("optuna.db")


@pytest.mark.parametrize("uri", ["http://localhost:9280", "https://mlflow.example.com"])
def test_remote_tracking_uri_is_rejected(uri: str) -> None:
    from utils.tracking import assert_local_tracking_uri

    with pytest.raises(ValueError, match="local"):
        assert_local_tracking_uri(uri)


def test_gitignore_excludes_raw_tracking_stores() -> None:
    text = Path(".gitignore").read_text(encoding="utf-8")
    assert "mlruns/" in text
    assert "optuna.db" in text


def test_mlflow_round_trip_in_a_subprocess(tmp_path: Path) -> None:
    tracking_dir = tmp_path / "mlruns"
    script = f"""
from pathlib import Path
import mlflow
from utils.tracking import configure_mlflow

uri = configure_mlflow(Path({str(tracking_dir)!r}), "tracking-test")
with mlflow.start_run(run_name="trial-0") as run:
    mlflow.log_param("seed", 1337)
    mlflow.log_metric("wrmsse", 1.25)
    run_id = run.info.run_id
loaded = mlflow.get_run(run_id)
assert loaded.data.params["seed"] == "1337"
assert loaded.data.metrics["wrmsse"] == 1.25
assert uri.startswith("file:")
"""
    subprocess.run(  # noqa: S603 -- fixed interpreter and in-test source
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_flatten_params_serializes_nested_config_without_losing_keys() -> None:
    from utils.tracking import flatten_params

    flattened = flatten_params(
        {
            "workflow": {"seed": 1337, "folds": [1829, 1857]},
            "model": {"name": "DLinear"},
        }
    )

    assert flattened == {
        "model.name": "DLinear",
        "workflow.folds": "[1829, 1857]",
        "workflow.seed": 1337,
    }


def test_tracked_run_logs_resolved_params_and_metrics(tmp_path: Path) -> None:
    from utils.tracking import tracked_run

    with tracked_run(
        path=tmp_path / "mlruns",
        experiment_name="tracked-run-test",
        run_name="DLinear-fold-1-seed-1337",
        params={"model": {"name": "DLinear"}, "seed": 1337},
    ) as active:
        active.log_metric("wrmsse", 1.125)
        run_id = active.active_run().info.run_id

    loaded = mlflow.get_run(run_id)
    assert loaded.data.params["model.name"] == "DLinear"
    assert loaded.data.params["seed"] == "1337"
    assert loaded.data.metrics["wrmsse"] == 1.125
