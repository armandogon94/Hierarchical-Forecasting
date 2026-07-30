#!/usr/bin/env python
"""Generate the architecture bakeoff leaderboard, figures, and prose from measurements."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfg.model_registry import load_model_catalog
from utils.runs import read_jsonl

MODELS = (
    "SeasonalNaive(7)",
    "LightGBM-Tweedie (direct)",
    "DLinear",
    "N-HiTS",
    "PatchTST",
    "MambaSSM",
)
DEEP_MODELS = ("DLinear", "N-HiTS", "PatchTST", "MambaSSM")
LIGHTGBM = "LightGBM-Tweedie (direct)"
ROLLING_FOLDS = ("fold_1", "fold_2", "fold_3", "fold_4")
RANKING_RECONCILERS = ("BottomUp", "MinT(ols)", "MinT(wls_struct)")
LEVEL_NAMES = {
    1: "Total",
    2: "State",
    3: "Store",
    4: "Category",
    5: "Department",
    6: "State x Category",
    7: "State x Dept",
    8: "Store x Category",
    9: "Store x Dept",
    10: "Item",
    11: "State x Item",
    12: "Item x Store",
}
MARKER_NAME = "architecture_bakeoff"


def summarize(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return a sample mean, standard deviation, and two-sided 95 percent t interval."""
    if not values:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = statistics.mean(values)
    if len(values) == 1:
        return {"n": 1, "mean": mean, "std": None, "ci95_low": None, "ci95_high": None}
    standard_deviation = statistics.stdev(values)
    half_width = float(t.ppf(0.975, len(values) - 1)) * standard_deviation / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": mean,
        "std": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _deduplicate(rows: Iterable[dict[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        latest[tuple(row.get(key) for key in keys)] = row
    return list(latest.values())


def _measurement_manifest(
    *,
    base_count: int,
    compute_count: int,
    reconciliation_count: int,
) -> dict[str, dict[str, str | int]]:
    """Reference auditable source rows without duplicating them in the summary export."""
    return {
        "base_by_seed_fold_level": {
            "path": "reports/architecture_bakeoff_measurements.jsonl",
            "rows": base_count,
        },
        "compute_by_seed_fold": {
            "path": "reports/compute.jsonl",
            "rows": compute_count,
        },
        "reconciliation_by_seed_fold": {
            "path": "reports/reconciliation.jsonl",
            "rows": reconciliation_count,
        },
    }


def _aggregate_measure(
    rows: Sequence[dict[str, Any]],
    *,
    value_key: str,
    final_seeds: Sequence[int],
    rolling_folds: Sequence[str],
) -> dict[str, Any]:
    by_seed_fold = {
        (int(row["seed"]), str(row["fold"])): float(row[value_key])
        for row in rows
        if row.get("seed") in final_seeds and row.get(value_key) is not None
    }
    seed_means = [
        statistics.mean([by_seed_fold[(seed, fold)] for fold in rolling_folds])
        for seed in final_seeds
        if all((seed, fold) in by_seed_fold for fold in rolling_folds)
    ]
    fold_means = [
        statistics.mean([by_seed_fold[(seed, fold)] for seed in final_seeds])
        for fold in rolling_folds
        if all((seed, fold) in by_seed_fold for seed in final_seeds)
    ]
    holdout_values = [
        by_seed_fold[(seed, "holdout")] for seed in final_seeds if (seed, "holdout") in by_seed_fold
    ]
    rolling = summarize(seed_means)
    rolling["seed_std"] = rolling.pop("std")
    rolling["fold_std"] = statistics.stdev(fold_means) if len(fold_means) > 1 else None
    rolling["n_folds"] = len(fold_means)
    return {"rolling": rolling, "holdout": summarize(holdout_values)}


def aggregate_model(
    rows: Sequence[dict[str, Any]],
    model: str,
    *,
    final_seeds: Sequence[int],
    rolling_folds: Sequence[str] = ROLLING_FOLDS,
) -> dict[str, Any]:
    """Aggregate one model while preserving seed uncertainty and temporal fold spread."""
    model_rows = _deduplicate(
        (
            row
            for row in rows
            if row.get("dataset") == "m5-full"
            and row.get("model") == model
            and row.get("reconciler") == "none"
        ),
        ("model", "seed", "fold", "level", "reconciler"),
    )
    headline_rows = [row for row in model_rows if row.get("level") == 1]
    result = _aggregate_measure(
        headline_rows,
        value_key="wrmsse",
        final_seeds=final_seeds,
        rolling_folds=rolling_folds,
    )
    result["levels"] = {}
    for level in range(1, 13):
        level_rows = [row for row in model_rows if row.get("level") == level]
        result["levels"][str(level)] = _aggregate_measure(
            level_rows,
            value_key="rmsse",
            final_seeds=final_seeds,
            rolling_folds=rolling_folds,
        )
    return result


def compare_deep_to_lightgbm(
    deep_results: dict[str, dict[str, Any]], lightgbm: dict[str, Any]
) -> dict[str, Any]:
    """Apply the preregistered combined-fold-spread separation rule at each level."""
    comparisons: list[dict[str, Any]] = []
    winners: set[str] = set()
    for model, result in deep_results.items():
        common_levels = sorted(
            set(result["levels"]) & set(lightgbm["levels"]),
            key=int,
        )
        for level_key in common_levels:
            level = int(level_key)
            deep_rolling = result["levels"][str(level)]["rolling"]
            gbm_rolling = lightgbm["levels"][str(level)]["rolling"]
            if deep_rolling["mean"] is None or gbm_rolling["mean"] is None:
                continue
            gap = float(deep_rolling["mean"]) - float(gbm_rolling["mean"])
            deep_spread = deep_rolling["fold_std"]
            gbm_spread = gbm_rolling["fold_std"]
            combined = (
                None
                if deep_spread is None or gbm_spread is None
                else math.hypot(float(deep_spread), float(gbm_spread))
            )
            separated = combined is not None and gap < -combined
            if separated:
                winners.add(model)
            comparisons.append(
                {
                    "model": model,
                    "level": level,
                    "deep_minus_lightgbm": gap,
                    "combined_fold_spread": combined,
                    "beats_beyond_fold_spread": separated,
                }
            )
    return {
        "criterion": (
            "deep mean is lower and its lead exceeds the root-sum-square of both "
            "models' temporal fold standard deviations"
        ),
        "comparisons": comparisons,
        "deep_models_beating_at_any_level": sorted(winners),
    }


def _aggregate_compute(
    rows: Sequence[dict[str, Any]], model: str, final_seeds: Sequence[int]
) -> dict[str, Any]:
    selected = _deduplicate(
        (
            row
            for row in rows
            if row.get("dataset") == "m5-full"
            and row.get("model") == model
            and row.get("seed") in final_seeds
            and row.get("fold") in (*ROLLING_FOLDS, "holdout")
        ),
        ("model", "seed", "fold"),
    )
    if not selected:
        return {
            "n_runs": 0,
            "parameter_count": None,
            "mean_fit_s": None,
            "mean_predict_s": None,
            "max_peak_rss_gb": None,
            "device": "not measured",
            "library": "not measured",
            "implementation_note": "not measured",
        }
    parameter_counts = {row.get("parameter_count") for row in selected}
    return {
        "n_runs": len(selected),
        "parameter_count": next(iter(parameter_counts)) if len(parameter_counts) == 1 else None,
        "mean_fit_s": statistics.mean(float(row["fit_s"]) for row in selected),
        "mean_predict_s": statistics.mean(float(row["predict_s"]) for row in selected),
        "max_peak_rss_gb": max(float(row["peak_rss_gb"]) for row in selected),
        "device": ", ".join(sorted({str(row.get("device", "not measured")) for row in selected})),
        "library": ", ".join(sorted({str(row.get("library", "not measured")) for row in selected})),
        "implementation_note": " ".join(
            sorted({str(row.get("implementation_note", "not measured")) for row in selected})
        ),
    }


def _aggregate_reconciliation(
    rows: Sequence[dict[str, Any]],
    *,
    final_seeds: Sequence[int],
) -> dict[str, Any]:
    selected = _deduplicate(
        (
            row
            for row in rows
            if row.get("dataset") == "m5-full"
            and row.get("model") in MODELS
            and row.get("seed") in final_seeds
            and row.get("wrmsse") is not None
        ),
        ("model", "seed", "fold", "reconciler"),
    )
    result: dict[str, Any] = {}
    methods = sorted({str(row["reconciler"]) for row in selected})
    for method in methods:
        result[method] = {}
        for model in MODELS:
            model_rows = [
                row for row in selected if row["model"] == model and row["reconciler"] == method
            ]
            result[method][model] = _aggregate_measure(
                model_rows,
                value_key="wrmsse",
                final_seeds=final_seeds,
                rolling_folds=ROLLING_FOLDS,
            )
    rankings: dict[str, list[str]] = {}
    for method, models in result.items():
        if method not in RANKING_RECONCILERS:
            continue
        complete = {
            model: values["rolling"]["mean"]
            for model, values in models.items()
            if values["rolling"]["n"] == len(final_seeds)
        }
        if len(complete) == len(MODELS):
            rankings[method] = sorted(complete, key=lambda model: float(complete[model]))
    return {
        "methods": result,
        "complete_rankings": rankings,
        "ranking_methods": list(RANKING_RECONCILERS),
        "excluded_from_ranking": {
            "MinT(wls_var)": (
                "variance-weighted solve is incomplete or numerically unstable on measured folds"
            ),
            "TopDown(fp)": "not applicable to the cross-classified M5 structure",
            "MiddleOut": "not applicable to the cross-classified M5 structure",
        },
    }


def _ranking_effect(
    models: dict[str, dict[str, Any]], reconciliation: dict[str, Any]
) -> dict[str, Any]:
    base = sorted(
        MODELS,
        key=lambda model: float(models[model]["rolling"]["mean"]),
    )
    changed = {
        method: ranking != base for method, ranking in reconciliation["complete_rankings"].items()
    }
    return {
        "base_ranking": base,
        "post_reconciliation_rankings": reconciliation["complete_rankings"],
        "ranking_changed": changed,
        "any_complete_method_changes_ranking": any(changed.values()),
    }


def build_export(
    metric_rows: Sequence[dict[str, Any]],
    compute_rows: Sequence[dict[str, Any]],
    reconciliation_rows: Sequence[dict[str, Any]],
    search: dict[str, Any],
) -> dict[str, Any]:
    """Build the machine-readable publication object."""
    catalog = load_model_catalog()
    final_seeds = tuple(catalog.tracking.final_seeds)
    models = {
        model: aggregate_model(metric_rows, model, final_seeds=final_seeds) for model in MODELS
    }
    for model in MODELS:
        models[model]["compute"] = _aggregate_compute(compute_rows, model, final_seeds)
    comparison = compare_deep_to_lightgbm(
        {model: models[model] for model in DEEP_MODELS},
        models[LIGHTGBM],
    )
    reconciliation = _aggregate_reconciliation(
        reconciliation_rows,
        final_seeds=final_seeds,
    )
    base_measurements = _deduplicate(
        (
            row
            for row in metric_rows
            if row.get("dataset") == "m5-full"
            and row.get("model") in MODELS
            and row.get("seed") in final_seeds
            and row.get("reconciler") == "none"
        ),
        ("model", "seed", "fold", "level", "reconciler"),
    )
    compute_measurements = _deduplicate(
        (
            row
            for row in compute_rows
            if row.get("dataset") == "m5-full"
            and row.get("model") in MODELS
            and row.get("seed") in final_seeds
        ),
        ("model", "seed", "fold"),
    )
    reconciliation_measurements = _deduplicate(
        (
            row
            for row in reconciliation_rows
            if row.get("dataset") == "m5-full"
            and row.get("model") in MODELS
            and row.get("seed") in final_seeds
        ),
        ("model", "seed", "fold", "reconciler"),
    )
    return {
        "schema_version": 1,
        "dataset": "m5-full",
        "metric": "WRMSSE overall and weighted mean RMSSE within each hierarchy level",
        "rolling_folds": list(ROLLING_FOLDS),
        "final_seeds": list(final_seeds),
        "models": models,
        "deep_vs_lightgbm": comparison,
        "reconciliation": reconciliation,
        "ranking_effect": _ranking_effect(models, reconciliation),
        "search_summary": {
            "source": "reports/deep_search_leaderboard.json",
            "objective": search["objective"],
            "models": search["models"],
            "overall_winner_vs_runner_up": search["overall_winner_vs_runner_up"],
        },
        "measurements": _measurement_manifest(
            base_count=len(base_measurements),
            compute_count=len(compute_measurements),
            reconciliation_count=len(reconciliation_measurements),
        ),
        "provenance": {
            "metrics": (
                "reports/metrics.jsonl and reports/architecture_bakeoff_measurements.jsonl"
            ),
            "compute": "reports/compute.jsonl",
            "reconciliation": "reports/reconciliation.jsonl",
            "registry": "cfg/model_registry.yaml",
            "best_parameters": "cfg/deep_best.json",
        },
    }


def _fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.{digits}f}"


def _interval(summary: dict[str, Any]) -> str:
    if summary["mean"] is None:
        return "not measured"
    if summary["ci95_low"] is None:
        return f"{summary['mean']:.4f}, CI not measured"
    return f"{summary['mean']:.4f} [{summary['ci95_low']:.4f}, {summary['ci95_high']:.4f}]"


def render_markdown(export: dict[str, Any], *, image_prefix: str) -> str:
    """Render the self-contained generated results section."""
    models = export["models"]
    deep_winners = export["deep_vs_lightgbm"]["deep_models_beating_at_any_level"]
    ranking_changed = export["ranking_effect"]["any_complete_method_changes_ranking"]
    winner = min(MODELS, key=lambda model: float(models[model]["rolling"]["mean"]))
    lines = [
        "## Architecture bakeoff: deep forecasters versus gradient boosting",
        "",
        (
            f"**Measured answer:** {winner} has the lowest four-fold mean WRMSSE. "
            + (
                "At least one deep entrant beats LightGBM at a hierarchy level by more than "
                "the combined temporal fold spread."
                if deep_winners
                else "No deep entrant beats LightGBM at any hierarchy level by more than "
                "the combined temporal fold spread."
            )
            + " "
            + (
                "At least one complete reconciler changes the model ranking."
                if ranking_changed
                else "No complete reconciler changes the model ranking."
            )
        ),
        "",
        "Rolling uncertainty uses three seed-level means across the four fixed folds. "
        "The separate fold standard deviation measures temporal variation. Holdout brackets "
        "are 95 percent t intervals across the three fixed seeds.",
        "",
        "| Model | Implementation | Params | Rolling WRMSSE mean | Fold SD | Seed SD "
        "| Rolling 95% CI | Holdout WRMSSE [95% CI] | Mean fit/fold (s) | Peak RSS (GB) | Device |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model in sorted(MODELS, key=lambda name: float(models[name]["rolling"]["mean"])):
        row = models[model]
        rolling = row["rolling"]
        compute = row["compute"]
        lines.append(
            f"| {model} | {compute['library']} | {_fmt(compute['parameter_count'], 0)} "
            f"| {_fmt(rolling['mean'])} | {_fmt(rolling['fold_std'])} "
            f"| {_fmt(rolling['seed_std'])} "
            f"| [{_fmt(rolling['ci95_low'])}, {_fmt(rolling['ci95_high'])}] "
            f"| {_interval(row['holdout'])} | {_fmt(compute['mean_fit_s'], 2)} "
            f"| {_fmt(compute['max_peak_rss_gb'], 2)} | {compute['device']} |"
        )
    lines.extend(
        [
            "",
            f'<img src="{image_prefix}architecture_bakeoff_by_level.png" width="900" '
            'alt="Measured rolling hierarchy-level errors with temporal fold spread for all '
            'six architecture bakeoff entrants.">',
            "",
            "<sub>This compares the fixed full-panel folds and reports temporal fold standard "
            "deviation. What this does not support: a claim about other datasets, longer "
            "training budgets, or feature-matched neural models.</sub>",
            "",
            "### All hierarchy levels",
            "",
            "| Level | Grouping | " + " | ".join(MODELS) + " |",
            "|---:|---|" + "---:|" * len(MODELS),
        ]
    )
    for level in range(1, 13):
        cells = []
        for model in MODELS:
            rolling = models[model]["levels"][str(level)]["rolling"]
            cells.append(f"{_fmt(rolling['mean'])} ± {_fmt(rolling['fold_std'])}")
        lines.append(f"| {level} | {LEVEL_NAMES[level]} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "### Hyperparameter search",
            "",
            "Every Optuna trial used the fixed pre-validation cutoff and two search seeds, and "
            "each seed run was logged to the local MLflow file store. Importance values below "
            "come from Optuna's importance calculation.",
            "",
            "| Model | Trials | Most important parameter | Importance | Best minus runner-up "
            "| Combined seed noise | Lead exceeds noise? |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for model in DEEP_MODELS:
        search_model = export["search_summary"]["models"][model]
        duel = search_model["winner_vs_runner_up"]
        important = search_model["most_important_parameter"]
        lines.append(
            f"| {model} | {search_model['n_completed_trials']} | {important} "
            f"| {_fmt(search_model['parameter_importance'][important])} "
            f"| {_fmt(duel['gap'])} | {_fmt(duel['combined_seed_noise'])} "
            f"| {'yes' if duel['lead_exceeds_seed_noise'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f'<img src="{image_prefix}architecture_search.png" width="900" '
            'alt="Every completed Optuna trial plotted against that model own most important '
            'parameter.">',
            "",
            "<sub>This shows all 32 completed configurations and their two-seed objective. "
            "What this does not support: treating a post-search winner as an unbiased test-set "
            "estimate or transferring importance across architectures.</sub>",
            "",
            "### Reconciliation and ranking",
            "",
            "| Model | Base rolling WRMSSE | MinT OLS rolling WRMSSE | Change |",
            "|---|---:|---:|---:|",
        ]
    )
    mint = export["reconciliation"]["methods"].get("MinT(ols)", {})
    for model in MODELS:
        base = models[model]["rolling"]["mean"]
        after = mint.get(model, {}).get("rolling", {}).get("mean")
        delta = None if after is None else float(after) - float(base)
        lines.append(f"| {model} | {_fmt(base)} | {_fmt(after)} | {_fmt(delta)} |")
    lines.extend(
        [
            "",
            "`MinT(wls_var)` remains in the machine-readable measurements, including failed and "
            "numerically unstable solves, but it is excluded from the useful ranking question. "
            "Only complete BottomUp, MinT OLS, and structural WLS results may define a post-"
            "reconciliation ranking.",
            "",
            f'<img src="{image_prefix}architecture_reconciliation.png" width="900" '
            'alt="Before and after MinT OLS rolling WRMSSE for every architecture entrant.">',
            "",
            "<sub>This tests ranking under the repository's existing reconciliation protocol. "
            "What this does not support: conclusions for TopDown or MiddleOut, which are not "
            "applicable to the cross-classified M5 hierarchy, or for incomplete covariance "
            "methods.</sub>",
            "",
            "**Implementation scope:** the deep entrants are target-history-only models, while "
            "LightGBM uses the repository's feature-rich tabular design. MambaSSM uses "
            "`mambapy==1.2.0`, a pure-PyTorch reimplementation, not the authors' `mamba_ssm` "
            "CUDA kernel. Its speed does not test the reference kernel's speed claims. MPS was "
            "unavailable in the sandbox, so all reported deep runs are measured CPU fallbacks.",
        ]
    )
    return "\n".join(lines)


def _replace_marker(text: str, generated: str) -> str:
    start = f"<!-- TABLE:{MARKER_NAME} -->"
    end = f"<!-- /TABLE:{MARKER_NAME} -->"
    if start not in text or end not in text:
        raise ValueError(f"missing marker pair {start!r}, {end!r}")  # noqa: TRY003
    before, remainder = text.split(start, 1)
    _, after = remainder.split(end, 1)
    return f"{before}{start}\n{generated}\n{end}{after}"


def _figure_bytes(export: dict[str, Any], kind: str) -> bytes:
    plt.close("all")
    if kind == "levels":
        figure, axis = plt.subplots(figsize=(12, 6.5))
        for model in MODELS:
            means = [
                export["models"][model]["levels"][str(level)]["rolling"]["mean"]
                for level in range(1, 13)
            ]
            spreads = [
                export["models"][model]["levels"][str(level)]["rolling"]["fold_std"]
                for level in range(1, 13)
            ]
            axis.errorbar(range(1, 13), means, yerr=spreads, marker="o", capsize=2, label=model)
        winners = export["deep_vs_lightgbm"]["deep_models_beating_at_any_level"]
        axis.set_title(
            "Deep models clear LightGBM fold spread at one or more levels"
            if winners
            else "No deep model clears LightGBM temporal fold spread at any level"
        )
        axis.set_xlabel("M5 hierarchy level")
        axis.set_ylabel("Rolling mean level RMSSE, lower is better")
        axis.set_xticks(range(1, 13))
        axis.legend(ncol=2, fontsize=8)
        axis.grid(alpha=0.25)
    elif kind == "search":
        figure, axes = plt.subplots(2, 2, figsize=(12, 8))
        for axis, model in zip(axes.flat, DEEP_MODELS, strict=True):
            info = export["search_summary"]["models"][model]
            parameter = info["most_important_parameter"]
            trials = info["trials"]
            raw_x = [trial["params"][parameter] for trial in trials]
            if all(isinstance(value, (int, float)) for value in raw_x):
                x_values = [float(value) for value in raw_x]
                axis.set_xlabel(parameter)
            else:
                labels = sorted({str(value) for value in raw_x})
                mapping = {value: index for index, value in enumerate(labels)}
                x_values = [mapping[str(value)] for value in raw_x]
                axis.set_xticks(range(len(labels)), labels)
                axis.set_xlabel(parameter)
            y_values = [trial["mean_wrmsse"] for trial in trials]
            y_error = [trial["seed_std"] for trial in trials]
            axis.errorbar(x_values, y_values, yerr=y_error, fmt="o", capsize=2)
            axis.set_title(f"{model}: Optuna ranks {parameter} first")
            axis.set_ylabel("Two-seed tuning WRMSSE")
            axis.grid(alpha=0.25)
        separated = sum(
            bool(
                export["search_summary"]["models"][model]["winner_vs_runner_up"][
                    "lead_exceeds_seed_noise"
                ]
            )
            for model in DEEP_MODELS
        )
        figure.suptitle(f"Only {separated} of 4 search winners clear combined seed noise")
    elif kind == "reconciliation":
        figure, axis = plt.subplots(figsize=(11, 6))
        base = [export["models"][model]["rolling"]["mean"] for model in MODELS]
        mint = export["reconciliation"]["methods"].get("MinT(ols)", {})
        after = [mint.get(model, {}).get("rolling", {}).get("mean") for model in MODELS]
        positions = list(range(len(MODELS)))
        width = 0.38
        axis.bar([position - width / 2 for position in positions], base, width, label="Base")
        axis.bar([position + width / 2 for position in positions], after, width, label="MinT OLS")
        axis.set_xticks(positions, MODELS, rotation=20, ha="right")
        axis.set_ylabel("Rolling mean WRMSSE, lower is better")
        changed = export["ranking_effect"]["ranking_changed"].get("MinT(ols)")
        axis.set_title(
            "MinT OLS changes the architecture ranking"
            if changed
            else "MinT OLS does not change the architecture ranking"
        )
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
    else:
        raise ValueError(f"unknown figure kind: {kind}")  # noqa: TRY003
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, metadata={"Software": "matplotlib"})
    plt.close(figure)
    return buffer.getvalue()


def _csv_bytes(export: dict[str, Any]) -> bytes:
    buffer = io.StringIO()
    fields = [
        "rank",
        "model",
        "rolling_mean_wrmsse",
        "fold_std",
        "seed_std",
        "rolling_ci95_low",
        "rolling_ci95_high",
        "holdout_mean_wrmsse",
        "holdout_ci95_low",
        "holdout_ci95_high",
        "parameter_count",
        "mean_fit_s",
        "mean_predict_s",
        "max_peak_rss_gb",
        "device",
        "library",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    ranked = sorted(MODELS, key=lambda model: float(export["models"][model]["rolling"]["mean"]))
    for rank, model in enumerate(ranked, start=1):
        result = export["models"][model]
        compute = result["compute"]
        writer.writerow(
            {
                "rank": rank,
                "model": model,
                "rolling_mean_wrmsse": result["rolling"]["mean"],
                "fold_std": result["rolling"]["fold_std"],
                "seed_std": result["rolling"]["seed_std"],
                "rolling_ci95_low": result["rolling"]["ci95_low"],
                "rolling_ci95_high": result["rolling"]["ci95_high"],
                "holdout_mean_wrmsse": result["holdout"]["mean"],
                "holdout_ci95_low": result["holdout"]["ci95_low"],
                "holdout_ci95_high": result["holdout"]["ci95_high"],
                "parameter_count": compute["parameter_count"],
                "mean_fit_s": compute["mean_fit_s"],
                "mean_predict_s": compute["mean_predict_s"],
                "max_peak_rss_gb": compute["max_peak_rss_gb"],
                "device": compute["device"],
                "library": compute["library"],
            }
        )
    return buffer.getvalue().encode()


def build_outputs(root: Path) -> dict[Path, bytes]:
    """Build every deterministic output without mutating the repository."""
    export = build_export(
        read_jsonl(root / "reports/metrics.jsonl")
        + read_jsonl(root / "reports/architecture_bakeoff_measurements.jsonl"),
        read_jsonl(root / "reports/compute.jsonl"),
        read_jsonl(root / "reports/reconciliation.jsonl"),
        json.loads((root / "reports/deep_search_leaderboard.json").read_text()),
    )
    outputs = {
        root / "reports/architecture_bakeoff_leaderboard.json": (
            json.dumps(export, indent=2, sort_keys=True) + "\n"
        ).encode(),
        root / "reports/architecture_bakeoff_leaderboard.csv": _csv_bytes(export),
        root / "reports/figures/architecture_bakeoff_by_level.png": _figure_bytes(export, "levels"),
        root / "reports/figures/architecture_search.png": _figure_bytes(export, "search"),
        root / "reports/figures/architecture_reconciliation.png": _figure_bytes(
            export, "reconciliation"
        ),
    }
    for relative_path, image_prefix in (
        ("README.md", "reports/figures/"),
        ("reports/RESULTS.md", "figures/"),
    ):
        path = root / relative_path
        generated = render_markdown(export, image_prefix=image_prefix)
        outputs[path] = _replace_marker(path.read_text(), generated).encode()
    return outputs


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    outputs = build_outputs(root)
    drift = [
        path
        for path, content in outputs.items()
        if not path.exists() or path.read_bytes() != content
    ]
    if args.check:
        if drift:
            print("architecture bakeoff outputs differ: " + ", ".join(str(path) for path in drift))
            return 1
        print("architecture bakeoff outputs are reproducible")
        return 0
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print("wrote " + ", ".join(str(path.relative_to(root)) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
