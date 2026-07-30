"""Local-only MLflow and Optuna configuration helpers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def local_mlflow_uri(path: str | Path) -> str:
    """Resolve an MLflow file-store path into an absolute file URI."""
    return Path(path).resolve().as_uri()


def local_optuna_uri(path: str | Path) -> str:
    """Resolve an Optuna SQLite path into an absolute storage URI."""
    return f"sqlite:///{Path(path).resolve().as_posix()}"


def assert_local_tracking_uri(uri: str) -> None:
    """Reject any tracking URI that could send run data over the network."""
    if uri.startswith(("file:", "sqlite:///")):
        return
    msg = f"tracking URI must be local, received {uri!r}"
    raise ValueError(msg)


def configure_mlflow(path: str | Path, experiment_name: str) -> str:
    """Configure a local MLflow file store and select the named experiment."""
    import mlflow

    store = Path(path).resolve()
    store.mkdir(parents=True, exist_ok=True)
    uri = local_mlflow_uri(store)
    assert_local_tracking_uri(uri)
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def flatten_params(
    values: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, str | int | float | bool]:
    """Flatten a resolved config into MLflow-safe parameter keys and values."""
    flattened: dict[str, str | int | float | bool] = {}
    for key in sorted(values):
        value = values[key]
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(flatten_params(value, prefix=name))
        elif isinstance(value, (list, tuple)):
            flattened[name] = json.dumps(value, sort_keys=True, default=str)
        elif isinstance(value, Path):
            flattened[name] = value.as_posix()
        elif value is None:
            flattened[name] = "null"
        elif isinstance(value, str | int | float | bool):
            flattened[name] = value
        else:
            flattened[name] = json.dumps(value, sort_keys=True, default=str)
    return flattened


@contextmanager
def tracked_run(
    *,
    path: str | Path,
    experiment_name: str,
    run_name: str,
    params: Mapping[str, Any],
) -> Iterator[Any]:
    """Open one local MLflow run and log the complete resolved parameters."""
    import mlflow

    configure_mlflow(path, experiment_name)
    flattened = flatten_params(params)
    with mlflow.start_run(run_name=run_name):
        items = list(flattened.items())
        for start in range(0, len(items), 90):
            mlflow.log_params(dict(items[start : start + 90]))
        yield mlflow
