#!/usr/bin/env python
"""Rescore saved base forecasts with weights local to each rolling origin.

No model is fitted. The script builds one scoring context per fold, reuses it across
every selected run/model, and writes deterministic corrected rows beside (not over)
the original run metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# See scripts/publish_metrics.py for why direct script execution needs this.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import metric_rows
from backtest.scoring import build_context
from cfg.schema import WorkflowConfig, load_workflow
from datasets.folds import Fold, RollingOrigin
from hierarchy.build import build_all
from hierarchy.weights import weights_for_cutoff
from utils.runs import read_jsonl, resolve_run, write_jsonl_atomic

OUTPUT_NAME = "metrics_origin_weights.jsonl"


class DatasetMismatchError(RuntimeError):
    """An explicit run was produced from a different dataset."""


class ForecastArtifactMismatchError(RuntimeError):
    """Published base rows and saved forecast files are not one-to-one."""


class ForecastRescoreError(RuntimeError):
    """A named saved forecast could not be loaded, aggregated, or scored."""


@dataclass(frozen=True, slots=True)
class ForecastMetadata:
    """Deterministic provenance retained from the run that produced a forecast."""

    old_wrmsse: float
    device: str
    git_sha: str


@dataclass(frozen=True, slots=True)
class Comparison:
    """One old-versus-origin-correct headline."""

    run_dir: Path
    model: str
    fold: str
    old_wrmsse: float
    new_wrmsse: float

    @property
    def delta(self) -> float:
        """Origin-correct score minus the previously published score."""
        return self.new_wrmsse - self.old_wrmsse


def _run_dataset(run: Path) -> str | None:
    """Read dataset provenance from run metadata or deterministic metric rows."""
    meta = run / "run_meta.json"
    if meta.is_file():
        try:
            return str(json.loads(meta.read_text(encoding="utf-8"))["config"]["DATA"]["DATASET"])
        except (KeyError, json.JSONDecodeError, TypeError):
            pass
    datasets = {
        str(row["dataset"])
        for row in read_jsonl(run / "metrics.jsonl")
        if row.get("dataset") is not None
    }
    return next(iter(datasets)) if len(datasets) == 1 else None


def matching_runs(cfg: WorkflowConfig, explicit: list[str] | None) -> list[Path]:
    """Resolve explicit runs or discover all metric-bearing runs for this dataset."""
    if explicit:
        runs = [resolve_run(path) for path in explicit]
        for run in runs:
            dataset = _run_dataset(run)
            if dataset != cfg.DATA.DATASET:
                msg = f"{run}: DATASET={dataset!r}, but config requires {cfg.DATA.DATASET!r}"
                raise DatasetMismatchError(msg)
        return runs
    return sorted(
        (
            run
            for run in Path(cfg.RESULTS.RUNS_DIR).glob("run_*")
            if run.is_dir()
            and (run / "metrics.jsonl").is_file()
            and _run_dataset(run) == cfg.DATA.DATASET
        ),
        key=lambda run: int(run.name.split("_")[1]),
    )


def _forecast_metadata(
    run: Path,
    cfg: WorkflowConfig,
    folds: dict[str, Fold],
) -> dict[tuple[str, str], ForecastMetadata]:
    """Collapse twelve old level rows to one validated metadata record per forecast."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in read_jsonl(run / "metrics.jsonl"):
        if row.get("dataset") != cfg.DATA.DATASET or row.get("reconciler") != "none":
            continue
        key = (str(row["fold"]), str(row["model"]))
        grouped.setdefault(key, []).append(row)

    metadata: dict[tuple[str, str], ForecastMetadata] = {}
    for key, rows in grouped.items():
        fold_name, _model = key
        fold = folds.get(fold_name)
        if fold is None:
            msg = f"{run / 'metrics.jsonl'}: base rows use unconfigured fold {fold_name!r}"
            raise ForecastArtifactMismatchError(msg)
        scores = {float(row["wrmsse"]) for row in rows}
        devices = {str(row["device"]) for row in rows}
        shas = {str(row["git_sha"]) for row in rows}
        train_ends = {int(row["train_end"]) for row in rows}
        horizons = {int(row["horizon"]) for row in rows}
        holdout_flags = {bool(row["is_holdout"]) for row in rows}
        seeds = {int(row["seed"]) for row in rows}
        if any(
            len(values) != 1
            for values in (scores, devices, shas, train_ends, horizons, holdout_flags, seeds)
        ):
            msg = f"{run / 'metrics.jsonl'}: inconsistent base-row metadata for {key}"
            raise ForecastArtifactMismatchError(msg)
        actual_fold = (
            next(iter(train_ends)),
            next(iter(horizons)),
            next(iter(holdout_flags)),
            next(iter(seeds)),
        )
        expected_fold = (fold.train_end, fold.horizon, fold.is_holdout, cfg.SEED)
        if actual_fold != expected_fold:
            msg = (
                f"{run / 'metrics.jsonl'}: {key} records "
                f"(train_end, horizon, is_holdout, seed)={actual_fold}, "
                f"expected {expected_fold} from the active config"
            )
            raise ForecastArtifactMismatchError(msg)
        metadata[key] = ForecastMetadata(
            old_wrmsse=next(iter(scores)),
            device=next(iter(devices)),
            git_sha=next(iter(shas)),
        )
    return metadata


def _forecast_files(run: Path, folds: list[Fold]) -> dict[tuple[str, str], Path]:
    """Discover every saved forecast array, including unconfigured fold directories."""
    configured = {fold.name for fold in folds}
    files: dict[tuple[str, str], Path] = {}
    for path in sorted(run.glob("*/*.npy")):
        if not path.name.startswith("base_"):
            msg = f"{path}: unsupported forecast filename; expected base_<model>.npy"
            raise ForecastArtifactMismatchError(msg)
        fold_name = path.parent.name
        if fold_name not in configured:
            msg = f"{path}: forecast is under unconfigured fold directory {fold_name!r}"
            raise ForecastArtifactMismatchError(msg)
        key = (fold_name, path.stem.removeprefix("base_"))
        files[key] = path
    return files


def _validate_artifact_sets(
    run: Path,
    metadata: dict[tuple[str, str], ForecastMetadata],
    files: dict[tuple[str, str], Path],
) -> None:
    """Refuse both missing saved forecasts and untraceable extra arrays."""
    missing = sorted(set(metadata) - set(files))
    if missing:
        fold, model = missing[0]
        expected = run / fold / f"base_{model}.npy"
        msg = (
            f"{expected}: published base metrics exist but the saved forecast is "
            f"missing ({len(missing)} missing artifact(s))"
        )
        raise ForecastArtifactMismatchError(msg)
    extra = sorted(set(files) - set(metadata))
    if extra:
        path = files[extra[0]]
        msg = f"{path}: saved forecast has no matching base-model rows in {run / 'metrics.jsonl'}"
        raise ForecastArtifactMismatchError(msg)


def _load_forecast(
    path: Path,
    *,
    n_bottom: int,
    horizon: int,
) -> NDArray[np.float64]:
    """Load and validate one bottom-level float array with a path-rich error."""
    try:
        forecast = np.load(path, allow_pickle=False)
    except Exception as exc:
        msg = f"{path}: cannot load saved forecast: {type(exc).__name__}: {exc}"
        raise ForecastRescoreError(msg) from exc
    expected = (n_bottom, horizon)
    if forecast.shape != expected:
        msg = f"{path}: forecast shape {forecast.shape} does not match required {expected}"
        raise ForecastRescoreError(msg)
    if forecast.dtype != np.dtype(np.float32):
        msg = f"{path}: forecast dtype {forecast.dtype} does not match required float32"
        raise ForecastRescoreError(msg)
    if not np.isfinite(forecast).all():
        msg = f"{path}: forecast contains non-finite values"
        raise ForecastRescoreError(msg)
    return np.asarray(forecast, dtype=np.float64)


def rescore(config_path: str, explicit_runs: list[str] | None = None) -> list[Comparison]:
    """Rescore every selected saved forecast and atomically write corrected rows."""
    cfg = load_workflow(config_path)
    runs = matching_runs(cfg, explicit_runs)
    if not runs:
        msg = f"{cfg.RESULTS.RUNS_DIR}: no metric-bearing runs for {cfg.DATA.DATASET!r}"
        raise FileNotFoundError(msg)

    folds = RollingOrigin.from_config(cfg).folds()
    fold_by_name = {fold.name: fold for fold in folds}
    metadata_by_run = {run: _forecast_metadata(run, cfg, fold_by_name) for run in runs}
    files_by_run = {run: _forecast_files(run, folds) for run in runs}
    for run in runs:
        _validate_artifact_sets(run, metadata_by_run[run], files_by_run[run])

    spec, matrix, _report = build_all(config_path)
    matrix_float = matrix.astype(np.float64)
    corrected_by_run: dict[Path, list[dict[str, Any]]] = {run: [] for run in runs}
    comparisons: list[Comparison] = []

    for fold in folds:
        fold_work = [
            (run, model, path)
            for run in runs
            for (fold_name, model), path in files_by_run[run].items()
            if fold_name == fold.name
        ]
        if not fold_work:
            continue
        weights = weights_for_cutoff(cfg, spec, matrix, fold.train_end)
        context = build_context(cfg, spec, matrix, weights, fold)

        for run, model, path in fold_work:
            metadata = metadata_by_run[run][(fold.name, model)]
            forecast_bottom = _load_forecast(
                path,
                n_bottom=spec.n_bottom,
                horizon=fold.horizon,
            )
            try:
                result = context.score(matrix_float @ forecast_bottom)
            except Exception as exc:
                msg = f"{path}: scoring failed: {type(exc).__name__}: {exc}"
                raise ForecastRescoreError(msg) from exc
            corrected_by_run[run].extend(
                metric_rows(
                    model=model,
                    reconciler="none",
                    fold=fold_by_name[fold.name],
                    result=result,
                    cfg=cfg,
                    device=metadata.device,
                    sha=metadata.git_sha,
                    weight_window=context.weight_window,
                )
            )
            comparisons.append(
                Comparison(
                    run_dir=run,
                    model=model,
                    fold=fold.name,
                    old_wrmsse=metadata.old_wrmsse,
                    new_wrmsse=round(float(result.wrmsse), 9),
                )
            )
        # Assignment evaluates the next build_context() before releasing the old
        # value. Delete explicitly so two full-panel contexts never overlap in RAM.
        del context

    for run, rows in corrected_by_run.items():
        rows.sort(
            key=lambda row: (
                str(row["dataset"]),
                str(row["model"]),
                str(row["reconciler"]),
                str(row["fold"]),
                int(row["level"]),
            )
        )
        write_jsonl_atomic(run / OUTPUT_NAME, rows)
    return comparisons


def _print_comparisons(rows: list[Comparison]) -> None:
    """Print exact old/new/delta headlines for operator review."""
    print(
        f"  {'run':<10} {'model':<34} {'fold':<9} "
        f"{'published':>12} {'origin-correct':>15} {'delta':>13}"
    )
    for row in sorted(rows, key=lambda item: (item.run_dir.name, item.model, item.fold)):
        print(
            f"  {row.run_dir.name:<10} {row.model:<34} {row.fold:<9} "
            f"{row.old_wrmsse:>12.9f} {row.new_wrmsse:>15.9f} {row.delta:>+13.9f}"
        )


def main(argv: list[str] | None = None) -> int:
    """Command-line entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    parser.add_argument(
        "-r",
        "--run",
        action="append",
        default=None,
        help="run directory; repeatable. Default: every matching run with metrics.jsonl",
    )
    args = parser.parse_args(argv)

    comparisons = rescore(args.config, args.run)
    print(f"OK  rescored {len(comparisons)} saved forecasts with {args.config}")
    _print_comparisons(comparisons)
    unchanged_holdout_drift = [
        row for row in comparisons if row.fold == "holdout" and row.delta != 0.0
    ]
    if unchanged_holdout_drift:
        print(
            "NOTE exact pre-save float64 scores are NOT RECOMPUTABLE from the saved "
            "float32 artifacts without retraining; nonzero holdout deltas are "
            "quantization, not origin-weight changes."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
