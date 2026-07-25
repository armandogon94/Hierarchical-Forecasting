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
from hierarchy.weights import load_weights
from reconciliation.bottom_up import BottomUpReference
from reconciliation.methods import ReconcileOutcome, run_reconciler
from utils.logging import configure_logging, get_logger
from utils.run_meta import git_sha
from utils.runs import append_jsonl, read_jsonl, resolve_run

log = get_logger(__name__)


def base_forecast_files(run_dir: Path, fold: Fold) -> dict[str, Path]:
    """Model name -> saved bottom-level base forecast for ``fold``."""
    d = run_dir / fold.name
    return {p.stem.removeprefix("base_"): p for p in sorted(d.glob("base_*.npy"))}


def residual_sample(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    run_dir: Path,
    prev: Fold | None,
    model: str,
) -> dict[str, NDArray[np.float64]] | None:
    """In-sample residual proxy from the preceding fold. ``None`` when there is none."""
    if prev is None:
        return None
    path = run_dir / prev.name / f"base_{model}.npy"
    if not path.is_file():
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
    run_dir: Path,
    fold: Fold,
    prev: Fold | None,
    sha: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconcile every (model, method) pair on one fold. Returns (metric rows, table rows)."""
    metrics: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    methods = list(cfg.RECONCILIATION.METHODS)
    if "MinTrace-mint_shrink" not in methods:
        methods.append("MinTrace-mint_shrink")  # attempted so the wall is MEASURED

    for model, path in base_forecast_files(run_dir, fold).items():
        base_b = np.load(path).astype(np.float64)
        base_a = s.astype(np.float64) @ base_b
        base_score = ctx.score(base_a)

        # A global bottom-level model aggregated through S is ALREADY coherent, so this
        # should be ~0. Publishing the measured value is the point.
        own = BottomUpReference(s, spec).reconcile(base_a)
        own_delta = float(np.abs(own - base_a).max())
        log.info("reconcile.base", fold=fold.name, model=model, own_bu_delta=own_delta)

        residuals = residual_sample(cfg, spec, s, run_dir, prev, model)

        for name in methods:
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
                        "scope": "no residual source",
                        "note": "first fold has no preceding fold to estimate residuals from",
                        "solve_s": 0.0,
                        "peak_rss_gb": 0.0,
                        "coherence": None,
                        "wrmsse": None,
                        "delta_vs_base": None,
                        "dataset": cfg.DATA.DATASET,
                        "git_sha": sha,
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
                        coverage=outcome.scope,
                        sha=sha,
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
    ap.add_argument("-i", "--run", default=None, help="run dir holding base forecasts")
    ap.add_argument("--folds", default=None, help="comma-separated fold names")
    args = ap.parse_args(argv)

    configure_logging()
    cfg = load_workflow(args.config)
    sha = git_sha()
    spec, s, _ = build_all(args.config)
    weights = load_weights(Path(cfg.DATA.PROCESSED_DIR) / "weights.parquet")

    runs_dir = Path(cfg.RESULTS.RUNS_DIR)
    run_dir = resolve_run(Path(args.run) if args.run else runs_dir / "latest")
    folds = RollingOrigin.from_config(cfg).folds()
    wanted = set(args.folds.split(",")) if args.folds else None

    all_metrics: list[dict[str, Any]] = []
    all_table: list[dict[str, Any]] = []
    for i, fold in enumerate(folds):
        if wanted and fold.name not in wanted:
            continue
        if not base_forecast_files(run_dir, fold):
            log.info("reconcile.no_base", fold=fold.name, run=str(run_dir))
            continue
        ctx = build_context(cfg, spec, s, weights, fold)
        m, t = reconcile_fold(
            cfg, spec, s, ctx, run_dir, fold, folds[i - 1] if i > 0 else None, sha
        )
        all_metrics.extend(m)
        all_table.extend(t)

    if all_metrics:
        out = Path(cfg.RESULTS.METRICS_FILE)
        append_jsonl(out, _merge(read_jsonl(out), all_metrics, METRIC_KEY))
        merged = _merge(read_jsonl(out), all_metrics, METRIC_KEY)
        out.unlink(missing_ok=True)
        append_jsonl(out, merged)

    suffix = "" if cfg.DATA.DATASET == "m5-full" else "_sample"
    tpath = Path(cfg.RESULTS.REPORTS_DIR) / f"reconciliation{suffix}.jsonl"
    merged_t = _merge(read_jsonl(tpath), all_table, ("model", "reconciler", "fold"))
    tpath.unlink(missing_ok=True)
    append_jsonl(tpath, merged_t)

    print(f"\n== 05_reconcile -> {tpath} ==")
    print(f"  {'model':<26}{'reconciler':<20}{'fold':<10}{'WRMSSE':>9}{'delta':>9}  scope")
    for r in all_table:
        w = f"{r['wrmsse']:.4f}" if r.get("wrmsse") is not None else "--"
        d = f"{r['delta_vs_base']:+.4f}" if r.get("delta_vs_base") is not None else "--"
        print(f"  {r['model']:<26}{r['reconciler']:<20}{r['fold']:<10}{w:>9}{d:>9}  {r['scope']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
