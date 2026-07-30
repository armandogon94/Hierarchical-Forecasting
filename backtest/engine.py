"""The rolling-origin driver: fold -> fit -> predict -> aggregate -> reconcile -> score.

Restartable per fold: a fold whose ``done`` marker exists is skipped, so an
interrupted run resumes instead of starting over (and a resumed run produces the same
JSONL as a straight-through one -- ``tests/backtest/test_engine_restart.py``).

**Two output files on purpose.**
``reports/metrics.jsonl`` carries only the DETERMINISTIC payload -- scores, counts,
provenance -- so two runs at seed 1337 on one commit produce byte-identical output.
``reports/compute.jsonl`` carries wall times and peak RSS, which are physically not
reproducible byte-for-byte. Splitting them is how both guarantees can be true at
once; pretending a timing is deterministic would make the byte-identical claim a lie.
See docs/adr/0009.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from cfg.model_registry import load_model_catalog
from cfg.schema import WorkflowConfig, load_workflow
from datasets.folds import Fold, RollingOrigin, assert_no_overlap
from hierarchy.aggregate import load_items
from hierarchy.build import build_all
from hierarchy.spec import HierarchySpec
from hierarchy.weights import save_weights, weight_window_for_cutoff, weights_for_cutoff
from models.protocols import (
    ContextBoundForecaster,
    Forecaster,
    InstrumentedForecaster,
    ReleasableForecaster,
)
from models.registry import create_model, load_all_models
from utils.logging import configure_logging, get_logger
from utils.resources import ResourceMonitor, assert_system_memory_headroom
from utils.run_meta import build_run_meta, git_sha, library_versions, write_run_meta
from utils.runs import (
    append_jsonl,
    create_run,
    read_jsonl,
    report_companion_path,
    write_jsonl_atomic,
)
from utils.seeding import set_seed
from utils.tracking import tracked_run

log = get_logger(__name__)

# Importing these modules is what populates the registry. Explicit, so the failure
# mode is an unused-import lint rather than a silently empty registry.


@dataclass(frozen=True, slots=True)
class FeatureContext:
    """What a feature-building model needs, INJECTED by the engine.

    Models never open a data file themselves. If they could, they could read past
    their own cutoff, and the leakage guarantee would rest on discipline instead of
    on structure.
    """

    cfg: WorkflowConfig
    items: Any
    bottom_ids: tuple[str, ...]
    horizon: int
    n_origins: int
    origin_stride: int


def load_hp_grids(paths: list[str]) -> dict[str, dict[str, Any]]:
    """Merge one or more cfg/hp_*.json grids, keyed by REGISTRY name."""
    grid: dict[str, dict[str, Any]] = {}
    for path in paths:
        p = Path(path)
        if not p.is_file():
            msg = f"hyperparameter file not found: {path}"
            raise FileNotFoundError(msg)
        grid.update(json.loads(p.read_text(encoding="utf-8")))
    return grid


class BudgetExceededError(RuntimeError):
    """A model blew its per-model wall-clock budget from ``cfg.BACKTEST.PER_MODEL_BUDGET_S``."""


class MetricWeightProvenanceError(RuntimeError):
    """Metric rows are missing or contradict their fold-local weight provenance."""


NOT_RECOMPUTABLE_STATUS = "NOT RECOMPUTABLE"
NOT_RECOMPUTABLE_REASON = "saved reconciled forecast unavailable; 05_reconcile.py was not run"


def assert_metric_weight_provenance(
    cfg: WorkflowConfig,
    rows: list[dict[str, Any]],
    *,
    source: str,
) -> None:
    """Crash if any metric row lacks the exact weight window for its train cutoff."""
    for row in rows:
        try:
            train_end = int(row["train_end"])
            actual = (int(row["weight_window_start"]), int(row["weight_window_end"]))
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"{source}: metric row lacks valid train/weight-window provenance: {row}"
            raise MetricWeightProvenanceError(msg) from exc
        expected = weight_window_for_cutoff(cfg, train_end)
        if actual != expected:
            msg = (
                f"{source}: metric row for fold={row.get('fold')!r} records "
                f"d_{actual[0]}..d_{actual[1]}, expected d_{expected[0]}..d_{expected[1]} "
                f"for train_end={train_end}"
            )
            raise MetricWeightProvenanceError(msg)


def metric_rows(
    *,
    model: str,
    reconciler: str,
    fold: Fold,
    result: Any,
    cfg: WorkflowConfig,
    device: str,
    sha: str,
    weight_window: tuple[int, int],
) -> list[dict[str, Any]]:
    """One deterministic JSONL row per level, plus the fold headline on each row."""
    total_series = sum(
        int(result.n_series_scored[level]) + int(result.n_series_excluded[level])
        for level in result.per_level
    )
    rows: list[dict[str, Any]] = []
    for r in result.as_rows():
        n_series = int(r["n_series"])
        n_excluded = int(r["n_series_excluded"])
        weight_covered = float(r["weight_covered"])
        rows.append(
            {
                "model": model,
                "reconciler": reconciler,
                "fold": fold.name,
                "is_holdout": fold.is_holdout,
                "train_end": fold.train_end,
                "horizon": fold.horizon,
                "weight_window_start": weight_window[0],
                "weight_window_end": weight_window[1],
                "level": r["level"],
                "rmsse": round(float(r["rmsse"]), 9),
                "wrmsse": round(float(result.wrmsse), 9),
                "n_series": n_series,
                "n_series_excluded": n_excluded,
                "weight_covered": round(weight_covered, 9),
                "coverage": coverage_label(
                    n_series=n_series,
                    total_series=total_series,
                    n_series_excluded=n_excluded,
                    weight_covered=weight_covered,
                ),
                "dataset": cfg.DATA.DATASET,
                "seed": cfg.SEED,
                "device": device,
                "git_sha": sha,
            }
        )
    return rows


def coverage_label(
    *,
    n_series: int,
    total_series: int,
    n_series_excluded: int,
    weight_covered: float,
) -> str:
    """Derive a coverage label from the exact counts carried by one metric row."""
    return (
        f"{n_series:,} of {total_series:,} "
        f"({n_series_excluded:,} excluded, {weight_covered:.5f} of weight)"
    )


def compute_row(
    *,
    model: str,
    fold: Fold,
    fit_s: float,
    predict_s: float,
    peak_rss_gb: float,
    device: str,
    cfg: WorkflowConfig,
    sha: str,
    parameter_count: int | None = None,
    family: str = "",
    library: str = "",
    implementation_note: str = "",
) -> dict[str, Any]:
    """The non-deterministic companion row: timings, memory, timestamp."""
    n_bottom = 30_490
    return {
        "model": model,
        "fold": fold.name,
        "fit_s": round(fit_s, 3),
        "predict_s": round(predict_s, 3),
        "peak_rss_gb": round(peak_rss_gb, 3),
        "ms_per_series": round(1000.0 * (fit_s + predict_s) / n_bottom, 4),
        "device": device,
        "dataset": cfg.DATA.DATASET,
        "seed": cfg.SEED,
        "parameter_count": parameter_count,
        "family": family,
        "library": library,
        "implementation_note": implementation_note,
        "usd": 0.0,
        "git_sha": sha,
        "utc_ts": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_model_on_fold(
    model: Forecaster,
    ctx: Any,
    fold: Fold,
    budget_s: int,
) -> tuple[NDArray[np.float64], float, float, float]:
    """Fit and predict one model on one fold. Returns bottom forecasts and measurements."""
    with ResourceMonitor() as rm:
        import time

        t0 = time.perf_counter()
        model.fit(ctx.y_train_bottom, fold.train_end)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        yhat_bottom = model.predict(fold.horizon)
        predict_s = time.perf_counter() - t1

    total = fit_s + predict_s
    if total > budget_s:
        msg = (
            f"{model.name} on {fold.name} took {total:.1f} s, budget is {budget_s} s. "
            "Cut its coverage and say so in the table rather than letting it run."
        )
        raise BudgetExceededError(msg)

    if yhat_bottom.shape != (ctx.spec.n_bottom, fold.horizon):
        msg = (
            f"{model.name} returned {yhat_bottom.shape}, "
            f"expected {(ctx.spec.n_bottom, fold.horizon)}"
        )
        raise ValueError(msg)
    return yhat_bottom, fit_s, predict_s, rm.peak_rss_gb


def select_folds(folds: list[Fold], wanted: set[str] | None) -> list[Fold]:
    """Keep configured fold order while allowing process-isolated fold jobs."""
    if wanted is None:
        return folds
    known = {fold.name for fold in folds}
    unknown = sorted(wanted - known)
    if unknown:
        msg = f"unknown fold names: {unknown}; available: {sorted(known)}"
        raise ValueError(msg)
    return [fold for fold in folds if fold.name in wanted]


def run(
    cfg: WorkflowConfig,
    config_path: str,
    model_names: list[str] | None = None,
    *,
    resume_from: Path | None = None,
    hp_files: list[str] | None = None,
    needs_torch: bool = False,
    fold_names: set[str] | None = None,
) -> Path:
    """Run the full rolling-origin backtest for ``model_names``. Returns the run dir."""
    # include_torch stays False: torch in this process makes LightGBM SIGSEGV.
    # The deep stage opts in, in its own process. ADR 0012.
    set_seed(cfg.SEED, include_torch=needs_torch)
    registered = load_all_models(include_deep=needs_torch)
    log.info("engine.registry", n_models=len(registered), models=registered)
    sha = git_sha()
    tracking = load_model_catalog().tracking
    versions = library_versions()
    names = model_names or list(cfg.MODEL.NAMES)

    spec: HierarchySpec
    s: sp.csr_matrix
    spec, s, _report = build_all(config_path)

    hp_grid = load_hp_grids(hp_files or [])
    fctx = FeatureContext(
        cfg=cfg,
        items=load_items(cfg),
        bottom_ids=spec.bottom_ids,
        horizon=cfg.BACKTEST.HORIZON,
        n_origins=cfg.FEATURES.N_ORIGINS,
        origin_stride=cfg.FEATURES.ORIGIN_STRIDE,
    )

    origin = RollingOrigin.from_config(cfg)
    folds = select_folds(origin.folds(), fold_names)
    assert_no_overlap(folds)

    run_dir = resume_from or create_run(cfg.RESULTS.RUNS_DIR, origin.names())
    write_run_meta(
        run_dir / "run_meta.json",
        build_run_meta(
            config=cfg.model_dump(mode="json"),
            config_path=config_path,
            seed=cfg.SEED,
            accelerator=cfg.MODEL.ACCELERATOR,
            stage="backtest",
        ),
    )

    metrics_path = run_dir / "metrics.jsonl"
    compute_path = run_dir / "compute.jsonl"

    for fold in folds:
        weights = weights_for_cutoff(cfg, spec, s, fold.train_end)
        save_weights(
            Path(cfg.DATA.PROCESSED_DIR) / f"weights_d{fold.train_end}.parquet",
            spec,
            weights,
        )
        marker = run_dir / fold.name / "done.json"
        if marker.exists():
            completed_rows = [
                row for row in read_jsonl(metrics_path) if row.get("fold") == fold.name
            ]
            if not completed_rows:
                msg = f"{marker}: completed fold has no metric rows to verify"
                raise MetricWeightProvenanceError(msg)
            assert_metric_weight_provenance(
                cfg,
                completed_rows,
                source=str(marker),
            )
            log.info("engine.fold_skip", fold=fold.name, reason="already complete")
            continue

        from backtest.scoring import build_context

        log.info("engine.fold_start", fold=fold.name, train_end=fold.train_end)
        ctx = build_context(
            cfg,
            spec,
            s,
            weights,
            fold,
        )
        log.info("engine.context", fold=fold.name, n_usable=ctx.n_usable, n_series=spec.n_series)

        fold_metrics: list[dict[str, Any]] = []
        fold_compute: list[dict[str, Any]] = []

        for name in names:
            available_fraction = assert_system_memory_headroom()
            log.info(
                "engine.memory_headroom",
                available_fraction=round(available_fraction, 4),
                model=name,
                fold=fold.name,
            )
            model = create_model(name, hp=hp_grid.get(name, {}), seed=cfg.SEED)
            metadata: InstrumentedForecaster | None = (
                model if isinstance(model, InstrumentedForecaster) else None
            )
            try:
                with tracked_run(
                    path=tracking.mlflow_dir,
                    experiment_name=tracking.experiment_name,
                    run_name=f"final-{model.name}-{fold.name}-seed-{cfg.SEED}",
                    params={
                        "workflow": cfg.model_dump(mode="json"),
                        "model": {} if metadata is None else metadata.resolved_params,
                        "model_name": model.name,
                        "family": "" if metadata is None else metadata.family,
                        "library": "" if metadata is None else metadata.library,
                        "implementation_note": (
                            "" if metadata is None else metadata.implementation_note
                        ),
                        "fold": fold.name,
                        "train_end": fold.train_end,
                        "horizon": fold.horizon,
                        "seed": cfg.SEED,
                        "resolved_compute_device": model.device,
                        "libraries": versions,
                    },
                ) as mlflow:
                    # Protocol, not hasattr: context binding is a declared property.
                    if isinstance(model, ContextBoundForecaster):
                        model.bind_context(fctx)
                    yhat_bottom, fit_s, predict_s, rss = run_model_on_fold(
                        model, ctx, fold, cfg.BACKTEST.PER_MODEL_BUDGET_S
                    )
                    # Score exactly the float32 bits that are persisted.
                    yhat_saved = yhat_bottom.astype(np.float32)
                    yhat_all = s.astype(np.float64) @ yhat_saved.astype(np.float64)
                    result = ctx.score(yhat_all)

                    log.info(
                        "engine.scored",
                        fold=fold.name,
                        model=model.name,
                        wrmsse=round(result.wrmsse, 6),
                        fit_s=round(fit_s, 2),
                    )
                    fold_metrics.extend(
                        metric_rows(
                            model=model.name,
                            reconciler="none",
                            fold=fold,
                            result=result,
                            cfg=cfg,
                            device=model.device,
                            sha=sha,
                            weight_window=ctx.weight_window,
                        )
                    )
                    parameter_count = None if metadata is None else metadata.parameter_count
                    fold_compute.append(
                        compute_row(
                            model=model.name,
                            fold=fold,
                            fit_s=fit_s,
                            predict_s=predict_s,
                            peak_rss_gb=rss,
                            device=model.device,
                            cfg=cfg,
                            sha=sha,
                            parameter_count=parameter_count,
                            family="" if metadata is None else metadata.family,
                            library="" if metadata is None else metadata.library,
                            implementation_note=(
                                "" if metadata is None else metadata.implementation_note
                            ),
                        )
                    )
                    tracked_metrics = {
                        "wrmsse": result.wrmsse,
                        "fit_s": fit_s,
                        "predict_s": predict_s,
                        "wall_time_s": fit_s + predict_s,
                        "peak_rss_gb": rss,
                        **{
                            f"level_{level}_weighted_rmsse": value
                            for level, value in result.per_level.items()
                        },
                    }
                    if parameter_count is not None:
                        tracked_metrics["parameter_count"] = float(parameter_count)
                        mlflow.log_param("parameter_count", parameter_count)
                    mlflow.log_metrics(tracked_metrics)
                    np.save(run_dir / fold.name / f"base_{model.name}.npy", yhat_saved)
            finally:
                if isinstance(model, ReleasableForecaster):
                    model.release()

        # Sort so the file is a function of the RESULTS, not of iteration order.
        fold_metrics.sort(key=lambda r: (r["model"], r["reconciler"], r["fold"], r["level"]))
        append_jsonl(metrics_path, fold_metrics)
        append_jsonl(compute_path, fold_compute)
        marker.write_text('{"status": "complete"}\n', encoding="utf-8")

    _publish(run_dir, cfg)
    return run_dir


METRIC_KEY = ("dataset", "model", "reconciler", "fold", "level", "seed")
COMPUTE_KEY = ("dataset", "model", "fold", "seed")


def _key_value(row: dict[str, Any], field: str) -> Any:
    """Read a merge key with a seed default for legacy one-seed artifacts."""
    if field == "seed":
        return row.get(field, 1337)
    return row[field]


def _merge(
    existing: list[dict[str, Any]], fresh: list[dict[str, Any]], key: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Merge fresh rows over existing ones, keyed by ``key``. Fresh always wins.

    Each stage (baselines, classical, GBM, deep) runs separately and knows only its
    own models, so publishing must ACCUMULATE. Overwriting here would silently delete
    the previous stage's rows from the single source of truth -- and the tables would
    then be regenerated, correctly, from an incomplete file.
    """
    merged = {tuple(_key_value(r, k) for k in key): r for r in existing}
    merged.update({tuple(_key_value(r, k) for k in key): r for r in fresh})
    return sorted(
        merged.values(),
        key=lambda row: tuple(str(_key_value(row, field)) for field in key),
    )


def _publish(run_dir: Path, cfg: WorkflowConfig) -> None:
    """Merge this run's deterministic metrics into the committed ``reports/`` files."""
    out = Path(cfg.RESULTS.METRICS_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    fresh = read_jsonl(run_dir / "metrics.jsonl")
    assert_metric_weight_provenance(cfg, fresh, source=str(run_dir / "metrics.jsonl"))
    existing = read_jsonl(out)
    valid_existing: list[dict[str, Any]] = []
    for row in existing:
        try:
            assert_metric_weight_provenance(cfg, [row], source=str(out))
        except MetricWeightProvenanceError:
            if row.get("reconciler") != "none":
                preserved = dict(row)
                preserved["origin_weight_status"] = NOT_RECOMPUTABLE_STATUS
                preserved["origin_weight_status_reason"] = NOT_RECOMPUTABLE_REASON
                valid_existing.append(preserved)
            continue
        valid_existing.append(row)
    dropped = len(existing) - len(valid_existing)
    if dropped:
        log.warning("engine.drop_legacy_metrics", path=str(out), n_rows=dropped)
    rows = _merge(valid_existing, fresh, METRIC_KEY)
    assert_metric_weight_provenance(
        cfg,
        [row for row in rows if row.get("origin_weight_status") != NOT_RECOMPUTABLE_STATUS],
        source=str(out),
    )
    write_jsonl_atomic(out, rows)

    cpath = report_companion_path(out, "compute")
    comp = _merge(read_jsonl(cpath), read_jsonl(run_dir / "compute.jsonl"), COMPUTE_KEY)
    write_jsonl_atomic(cpath, comp)


def main(argv: list[str] | None = None) -> int:
    """Stages 02/03/04 entrypoint."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    ap.add_argument("-m", "--models", default=None, help="comma-separated model names")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--folds", default=None, help="comma-separated fold names")
    ap.add_argument("--resume", default=None, help="existing runs/run_N to resume")
    ap.add_argument(
        "--needs-torch",
        action="store_true",
        help="seed torch too. ONLY for the neural stage: torch + LightGBM in one "
        "process is a measured SIGSEGV (ADR 0012).",
    )
    ap.add_argument(
        "-p",
        "--hyperparameters",
        action="append",
        default=None,
        help="cfg/hp_*.json grid; repeatable. Zero hyperparameters live in Python.",
    )
    args = ap.parse_args(argv)

    configure_logging()
    cfg = load_workflow(args.config)
    if args.seed is not None:
        cfg = cfg.model_copy(update={"SEED": args.seed})
    names = [n.strip() for n in args.models.split(",")] if args.models else None

    run_dir = run(
        cfg,
        args.config,
        names,
        resume_from=Path(args.resume) if args.resume else None,
        hp_files=args.hyperparameters,
        needs_torch=args.needs_torch,
        fold_names=(
            None
            if args.folds is None
            else {name.strip() for name in args.folds.split(",") if name.strip()}
        ),
    )

    rows = read_jsonl(run_dir / "metrics.jsonl")
    print(f"\n== backtest -> {run_dir} ==")
    print(f"  {'model':<22} {'fold':<10} {'WRMSSE':>10}")
    seen: set[tuple[str, str]] = set()
    for r in sorted(rows, key=lambda r: (r["model"], r["fold"])):
        key = (r["model"], r["fold"])
        if key in seen:
            continue
        seen.add(key)
        print(f"  {r['model']:<22} {r['fold']:<10} {r['wrmsse']:>10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
