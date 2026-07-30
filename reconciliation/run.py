"""Stage 05 -- apply every reconciler to the saved base forecasts and score the result.

**Where the residuals come from.** ``MinTrace(wls_var)`` and ``MinTrace(mint_shrink)``
need in-sample errors. Rather than refit anything, this stage uses the IMMEDIATELY
PRECEDING fold's out-of-sample errors: for the holdout (train ≤ d_1941) the residual
sample is fold_4's 28-day errors over ``d_1914…d_1941``, which is strictly earlier and
strictly disjoint. That is honest by construction -- no reconciler ever sees the window
it is about to be scored on -- and it means fold_1 has no residual source, so
variance-based methods start at fold_2. Documented in ``docs/adr/0013``.

The trade-off is stated rather than hidden: 28 columns is a thin sample for a variance
estimate, and it is thinner still for a 42,840 x 42,840 covariance. That is part of why
``MinT(shrink)`` is expected to struggle here quite apart from its memory cost.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from backtest.engine import METRIC_KEY, _merge, metric_rows
from backtest.scoring import ScoringContext, build_context
from cfg.schema import WorkflowConfig, load_workflow
from datasets.folds import Fold, RollingOrigin
from hierarchy.build import build_all
from hierarchy.spec import HierarchySpec
from hierarchy.weights import save_weights, weights_for_cutoff
from reconciliation.bottom_up import BottomUpReference
from reconciliation.methods import ReconcileOutcome, run_reconciler
from utils.logging import configure_logging, get_logger
from utils.run_meta import git_sha
from utils.runs import read_jsonl, report_companion_path, resolve_run, write_jsonl_atomic

log = get_logger(__name__)


class DatasetMismatchError(RuntimeError):
    """A run directory was produced by a different DATASET than the active config."""


def filter_methods(
    configured: list[str],
    requested: set[str] | None,
) -> list[str]:
    """Select configured reconciliation methods while preserving config order."""
    if requested is None:
        return list(configured)
    unknown = requested - set(configured)
    if unknown:
        msg = f"unknown reconciliation methods: {sorted(unknown)}"
        raise ValueError(msg)
    return [name for name in configured if name in requested]


def run_dataset(run_dir: Path) -> str | None:
    """The DATASET a run was produced with, from its own run_meta.json."""
    meta = run_dir / "run_meta.json"
    if not meta.is_file():
        return None
    try:
        return str(json.loads(meta.read_text(encoding="utf-8"))["config"]["DATA"]["DATASET"])
    except (KeyError, json.JSONDecodeError):
        return None


def matching_runs(cfg: WorkflowConfig, explicit: list[str] | None) -> list[Path]:
    """Run dirs whose DATASET matches the active config, oldest first.

    Base forecasts accumulate across stages -- baselines in one run, the classical
    family in another, the GBM in a third -- so reconciliation must look at ALL of
    them, not just ``runs/latest``.

    A hard guard, because this bit me: ``runs/latest`` is shared between the full and
    sample configs, so after a sample run it points at a 200-series run. Reconciling
    that against the 30,490-column full-panel S fails with an opaque scipy dimension
    error 90 seconds in. Now it fails immediately, by name.
    """
    runs_dir = Path(cfg.RESULTS.RUNS_DIR)
    if explicit:
        dirs = [resolve_run(Path(e)) for e in explicit]
        for d in dirs:
            ds = run_dataset(d)
            if ds is not None and ds != cfg.DATA.DATASET:
                msg = (
                    f"{d} was produced with DATASET={ds!r} but this config is "
                    f"{cfg.DATA.DATASET!r}. Reconciling across datasets is meaningless."
                )
                raise DatasetMismatchError(msg)
        return dirs
    return sorted(
        (p for p in runs_dir.glob("run_*") if p.is_dir() and run_dataset(p) == cfg.DATA.DATASET),
        key=lambda p: int(p.name.split("_")[1]),
    )


def base_forecast_files(run_dirs: list[Path], fold: Fold) -> dict[str, Path]:
    """Model name -> saved bottom-level base forecast, merged over runs (newest wins)."""
    out: dict[str, Path] = {}
    for run_dir in run_dirs:
        for p in sorted((run_dir / fold.name).glob("base_*.npy")):
            out[p.stem.removeprefix("base_")] = p
    return out


def residual_sample(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    run_dirs: list[Path],
    prev: Fold | None,
    model: str,
) -> dict[str, NDArray[np.float64]] | None:
    """In-sample residual proxy from the preceding fold. ``None`` when there is none."""
    if prev is None:
        return None
    path = base_forecast_files(run_dirs, prev).get(model)
    if path is None or not path.is_file():
        return None
    from hierarchy.aggregate import actuals_panel

    yhat_b = np.load(path).astype(np.float64)
    yhat_a = s.astype(np.float64) @ yhat_b
    days = prev.test_days
    y_a = s @ actuals_panel(cfg, spec, days[0], days[-1])
    return {"y_insample": y_a.astype(np.float64), "y_hat_insample": yhat_a}


def reconcile_fold(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    ctx: ScoringContext,
    run_dirs: list[Path],
    fold: Fold,
    prev: Fold | None,
    sha: str,
    only_models: set[str] | None = None,
    only_methods: set[str] | None = None,
    shrink_model: str = "LightGBM-Tweedie (direct)",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconcile every (model, method) pair on one fold. Returns (metric rows, table rows)."""
    metrics: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    methods = filter_methods(list(cfg.RECONCILIATION.METHODS), only_methods)

    files = base_forecast_files(run_dirs, fold)
    if only_models:
        files = {m: p for m, p in files.items() if m in only_models}

    for model, path in files.items():
        # MEASURED, full panel: one MinTrace(mint_shrink) attempt costs ~9 min of wall
        # time and then fails inside hierarchicalforecast. Attempting it for all 11
        # models x 2 folds would be ~3.3 h, which blows the 25-min stage budget for a
        # method we already know does not produce a score. So it is attempted ONCE, for
        # the designated model, and the measured outcome is published for that row.
        # docs/adr/0005.
        per_model = methods if model != shrink_model else [*methods, "MinTrace-mint_shrink"]
        base_b = np.load(path).astype(np.float64)
        base_a = s.astype(np.float64) @ base_b
        base_score = ctx.score(base_a)

        # A global bottom-level model aggregated through S is ALREADY coherent, so this
        # should be ~0. Publishing the measured value is the point.
        own = BottomUpReference(s, spec).reconcile(base_a)
        own_delta = float(np.abs(own - base_a).max())
        log.info("reconcile.base", fold=fold.name, model=model, own_bu_delta=own_delta)

        residuals = residual_sample(cfg, spec, s, run_dirs, prev, model)

        for name in per_model:
            if residuals is None and name in {
                "MinTrace-wls_var",
                "MinTrace-mint_shrink",
                "TopDown",
                "MiddleOut",
            }:
                table.append(
                    {
                        "model": model,
                        "reconciler": name,
                        "fold": fold.name,
                        "seed": cfg.SEED,
                        "scope": "no residual source",
                        "note": "first fold has no preceding fold to estimate residuals from",
                        "solve_s": 0.0,
                        "peak_rss_gb": 0.0,
                        "coherence": None,
                        "wrmsse": None,
                        "delta_vs_base": None,
                        "dataset": cfg.DATA.DATASET,
                        "git_sha": sha,
                        "weight_window_start": ctx.weight_window[0],
                        "weight_window_end": ctx.weight_window[1],
                    }
                )
                continue

            outcome: ReconcileOutcome = run_reconciler(
                name,
                spec,
                s,
                base_a,
                residuals,
                cfg.RECONCILIATION.COHERENCE_ATOL,
                cfg.RECONCILIATION.MEMORY_CEILING_GB,
            )
            row: dict[str, Any] = {
                "model": model,
                "reconciler": outcome.name,
                "fold": fold.name,
                "seed": cfg.SEED,
                "scope": outcome.scope,
                "note": outcome.note,
                "solve_s": round(outcome.solve_s, 3),
                "peak_rss_gb": round(outcome.peak_rss_gb, 3),
                "coherence": (
                    None
                    if outcome.coherence is None
                    else float(f"{outcome.coherence.max_abs_violation:.3e}")
                ),
                "dataset": cfg.DATA.DATASET,
                "git_sha": sha,
                "weight_window_start": ctx.weight_window[0],
                "weight_window_end": ctx.weight_window[1],
            }
            if not outcome.ran or outcome.forecasts is None:
                row["wrmsse"] = None
                row["delta_vs_base"] = None
                log.info("reconcile.skipped", fold=fold.name, method=name, note=outcome.note)
            else:
                res = ctx.score(outcome.forecasts)
                row["wrmsse"] = round(res.wrmsse, 9)
                row["delta_vs_base"] = round(res.wrmsse - base_score.wrmsse, 9)
                row["lvl1_rmsse"] = round(res.per_level[1], 9)
                row["lvl12_rmsse"] = round(res.per_level[12], 9)
                metrics.extend(
                    metric_rows(
                        model=model,
                        reconciler=outcome.name,
                        fold=fold,
                        result=res,
                        cfg=cfg,
                        device="cpu",
                        sha=sha,
                        weight_window=ctx.weight_window,
                    )
                )
                log.info(
                    "reconcile.scored",
                    fold=fold.name,
                    model=model,
                    method=outcome.name,
                    wrmsse=round(res.wrmsse, 6),
                    delta=round(res.wrmsse - base_score.wrmsse, 6),
                    coherence=row["coherence"],
                )
            table.append(row)
    return metrics, table


def main(argv: list[str] | None = None) -> int:
    """Stage 05 entrypoint."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument(
        "-i",
        "--run",
        action="append",
        default=None,
        help="run dir holding base forecasts; repeatable. Default: every run dir whose "
        "DATASET matches the config.",
    )
    ap.add_argument("--folds", default=None, help="comma-separated fold names")
    ap.add_argument("--models", default=None, help="comma-separated base model names")
    ap.add_argument(
        "--methods",
        default=None,
        help="comma-separated configured reconciliation method names",
    )
    ap.add_argument(
        "--shrink-model",
        default="LightGBM-Tweedie (direct)",
        help="the ONE model MinTrace(mint_shrink) is attempted for (~9 min per attempt)",
    )
    args = ap.parse_args(argv)

    configure_logging()
    cfg = load_workflow(args.config)
    if args.seed is not None:
        cfg = cfg.model_copy(update={"SEED": args.seed})
    sha = git_sha()
    spec, s, _ = build_all(args.config)

    run_dirs = matching_runs(cfg, args.run)
    if not run_dirs:
        log.info("reconcile.no_runs", dataset=cfg.DATA.DATASET)
        return 1
    log.info("reconcile.runs", dirs=[str(d) for d in run_dirs], dataset=cfg.DATA.DATASET)
    folds = RollingOrigin.from_config(cfg).folds()
    wanted = set(args.folds.split(",")) if args.folds else None
    only = set(args.models.split(",")) if args.models else None
    only_methods = set(args.methods.split(",")) if args.methods else None

    all_metrics: list[dict[str, Any]] = []
    all_table: list[dict[str, Any]] = []
    for i, fold in enumerate(folds):
        if wanted and fold.name not in wanted:
            continue
        if not base_forecast_files(run_dirs, fold):
            log.info("reconcile.no_base", fold=fold.name)
            continue
        weights = weights_for_cutoff(cfg, spec, s, fold.train_end)
        save_weights(
            Path(cfg.DATA.PROCESSED_DIR) / f"weights_d{fold.train_end}.parquet",
            spec,
            weights,
        )
        ctx = build_context(
            cfg,
            spec,
            s,
            weights,
            fold,
        )
        m, t = reconcile_fold(
            cfg,
            spec,
            s,
            ctx,
            run_dirs,
            fold,
            folds[i - 1] if i > 0 else None,
            sha,
            only_models=only,
            only_methods=only_methods,
            shrink_model=args.shrink_model,
        )
        all_metrics.extend(m)
        all_table.extend(t)
        out = Path(cfg.RESULTS.METRICS_FILE)
        if all_metrics:
            write_jsonl_atomic(out, _merge(read_jsonl(out), all_metrics, METRIC_KEY))
        tpath = report_companion_path(cfg.RESULTS.METRICS_FILE, "reconciliation")
        write_jsonl_atomic(
            tpath,
            _merge(
                read_jsonl(tpath),
                all_table,
                ("model", "reconciler", "fold", "seed"),
            ),
        )

    tpath = report_companion_path(cfg.RESULTS.METRICS_FILE, "reconciliation")
    print(f"\n== 05_reconcile -> {tpath} ==")
    print(f"  {'model':<26}{'reconciler':<20}{'fold':<10}{'WRMSSE':>9}{'delta':>9}  scope")
    for r in all_table:
        w = f"{r['wrmsse']:.4f}" if r.get("wrmsse") is not None else "--"
        d = f"{r['delta_vs_base']:+.4f}" if r.get("delta_vs_base") is not None else "--"
        print(f"  {r['model']:<26}{r['reconciler']:<20}{r['fold']:<10}{w:>9}{d:>9}  {r['scope']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
