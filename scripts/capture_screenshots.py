#!/usr/bin/env python
"""Regenerate every committed figure from ``reports/metrics.jsonl``.

This project has no UI, so the visual proof is FIGURES rather than browser screenshots.
Every image in the README is produced by this script from the metrics file, so it is
**regenerable, not a hand-captured one-off**. Wired to ``make figures``.

Figures rendered from either fixture dataset are captioned
``fixture data: illustrative only, not a result`` directly on the axes, so a screenshot
of a screenshot still carries the warning.
"""

from __future__ import annotations

import argparse
import statistics as stats
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # never plt.show(); this must work headless in CI
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfg.schema import load_workflow
from scripts.check_results_table import aggregate_reconciliation_rows, load_result_rows
from utils.runs import read_jsonl, report_companion_path

OUT = Path("reports/figures")
LEVEL_LABELS = [
    "1 Total",
    "2 State",
    "3 Store",
    "4 Cat",
    "5 Dept",
    "6 St×Cat",
    "7 St×Dept",
    "8 Sto×Cat",
    "9 Sto×Dept",
    "10 Item",
    "11 St×Item",
    "12 Item×Sto",
]
LEVEL_FINDING_LABELS = [
    "total",
    "state",
    "store",
    "category",
    "department",
    "state by category",
    "state by department",
    "store by category",
    "store by department",
    "item",
    "state by item",
    "item by store",
]
PALETTE = ["#0b3d91", "#7a1f1f", "#14532d", "#8a5a00", "#4b2e83", "#0f6f7a"]
TABLE_3_BASE_MODEL = "LightGBM-Tweedie (direct)"
APPLICABLE_RECONCILERS = ("BottomUp", "MinT(ols)", "MinT(wls_struct)", "MinT(wls_var)")
PUBLISHED_FIGURES = (
    "fold_spread.png",
    "gbm_vs_baseline_by_level.png",
    "reconciliation_by_level.png",
    "reconciliation_delta.png",
    "results_by_level.png",
)
NOT_RECOMPUTABLE_STATUS = "NOT RECOMPUTABLE"


def figure_rows(metrics: Path, dataset: str) -> list[dict[str, Any]]:
    """Load full-panel archive rows without mixing them into fixture figures."""
    if dataset == "m5-full":
        return load_result_rows(metrics.parent)
    return read_jsonl(metrics)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )


def _sample_warning(ax: Any, is_fixture: bool) -> None:
    """Stamp the fixture-data caption ON the axes so it cannot be cropped away."""
    if is_fixture:
        ax.text(
            0.5,
            0.5,
            "fixture data: illustrative only, not a result",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            color="#7a1f1f",
            alpha=0.28,
            rotation=18,
            zorder=10,
        )


def per_level(rows: list[dict], model: str, fold: str, rec: str = "none") -> list[float | None]:
    """Per-level RMSSE for one (model, fold, reconciler), levels 1..12."""
    d = {
        r["level"]: r["rmsse"]
        for r in rows
        if r["model"] == model and r["fold"] == fold and r["reconciler"] == rec
    }
    return [d.get(lv) for lv in range(1, 13)]


def per_level_fold_summary(
    rows: list[dict[str, Any]],
    model: str,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return four-fold mean, standard deviation, and holdout RMSSE by level."""
    means: list[float | None] = []
    spreads: list[float | None] = []
    holdout = per_level(rows, model, "holdout")
    for level in range(1, 13):
        values = [
            float(row["rmsse"])
            for row in rows
            if row.get("model") == model
            and row.get("level") == level
            and row.get("fold") != "holdout"
            and row.get("reconciler") == "none"
            and row.get("origin_weight_status") != NOT_RECOMPUTABLE_STATUS
            and row.get("rmsse") is not None
        ]
        means.append(stats.mean(values) if values else None)
        spreads.append(stats.stdev(values) if len(values) > 1 else None)
    return means, spreads, holdout


def fig_results_by_level(rows: list[dict], is_sample: bool, models: list[str]) -> Path:
    """Per-level four-fold mean and standard deviation for representative models."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = list(range(1, 13))
    plotted = 0
    summaries: dict[str, list[float]] = {}
    for m in models:
        means, spreads, _holdout = per_level_fold_summary(rows, m)
        if any(value is None for value in means + spreads):
            continue
        measured_means = [float(value) for value in means]
        measured_spreads = [float(value) for value in spreads]
        color = PALETTE[plotted % len(PALETTE)]
        ax.plot(
            x,
            measured_means,
            marker="o",
            ms=3.5,
            lw=1.6,
            label=m,
            color=color,
        )
        ax.fill_between(
            x,
            [
                mean - spread
                for mean, spread in zip(
                    measured_means,
                    measured_spreads,
                    strict=True,
                )
            ],
            [
                mean + spread
                for mean, spread in zip(
                    measured_means,
                    measured_spreads,
                    strict=True,
                )
            ],
            color=color,
            alpha=0.09,
            linewidth=0,
        )
        summaries[m] = measured_means
        plotted += 1
    ax.set_xticks(list(x))
    ax.set_xticklabels(LEVEL_LABELS, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("4-fold mean weighted RMSSE (lower is better)")
    direct = summaries.get("LightGBM-Tweedie (direct)")
    competitors = [
        values for model, values in summaries.items() if model != "LightGBM-Tweedie (direct)"
    ]
    direct_leads = (
        direct is not None
        and bool(competitors)
        and all(value < other[level] for level, value in enumerate(direct) for other in competitors)
    )
    if direct_leads:
        title = "Direct LightGBM leads across 4-fold means at all 12 levels"
    else:
        title = "Measured accuracy changes across the hierarchy"
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncols=2)
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    p = OUT / "results_by_level.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_gbm_vs_baseline(rows: list[dict], is_sample: bool) -> Path | None:
    """The headline comparison, per level."""
    _style()
    gbm, gbm_spread, gbm_holdout = per_level_fold_summary(
        rows,
        "LightGBM-Tweedie (direct)",
    )
    base, base_spread, base_holdout = per_level_fold_summary(
        rows,
        "SeasonalNaive(7)",
    )
    if any(
        value is None
        for value in gbm + gbm_spread + gbm_holdout + base + base_spread + base_holdout
    ):
        return None
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = list(range(1, 13))
    w = 0.4
    ax.bar(
        [i - w / 2 for i in x],
        base,
        w,
        yerr=base_spread,
        capsize=3,
        label="SeasonalNaive(7)",
        color=PALETTE[0],
    )
    ax.bar(
        [i + w / 2 for i in x],
        gbm,
        w,
        yerr=gbm_spread,
        capsize=3,
        label="LightGBM-Tweedie (direct)",
        color=PALETTE[2],
    )
    ax.scatter(
        [i - w / 2 for i in x],
        base_holdout,
        marker="D",
        s=13,
        color="#111827",
        label="holdout",
        zorder=5,
    )
    ax.scatter(
        [i + w / 2 for i in x],
        gbm_holdout,
        marker="D",
        s=13,
        color="#111827",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_LABELS, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("4-fold mean weighted RMSSE (lower is better)")
    if all(float(gbm[level]) < float(base[level]) for level in range(12)):
        title = "LightGBM beats the weekly baseline across rolling-origin means"
    else:
        title = "LightGBM and the weekly baseline trade wins across hierarchy levels"
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    p = OUT / "gbm_vs_baseline_by_level.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_reconciliation_delta(
    path: Path,
    is_sample: bool,
    _metric_rows: list[dict[str, Any]],
) -> Path | None:
    """Plot Table 3 holdout deltas for the applicable reconciliation methods."""
    rows = aggregate_reconciliation_rows(read_jsonl(path))
    valid_reconcilers = set(reconciliation_per_level_deltas(_metric_rows))
    deltas = {
        row["reconciler"]: float(row["delta_vs_base"])
        for row in rows
        if row.get("model") == TABLE_3_BASE_MODEL
        and row.get("fold") == "holdout"
        and row.get("reconciler") in APPLICABLE_RECONCILERS
        and row.get("reconciler") in valid_reconcilers
        and row.get("delta_vs_base") is not None
    }
    coherence = {
        row["reconciler"]: float(row["coherence"])
        for row in rows
        if row.get("model") == TABLE_3_BASE_MODEL
        and row.get("fold") == "holdout"
        and row.get("reconciler") in APPLICABLE_RECONCILERS
        and row.get("reconciler") in valid_reconcilers
        and row.get("coherence") is not None
    }
    names = [name for name in APPLICABLE_RECONCILERS if name in deltas]
    if not names:
        return None

    _style()
    vals = [deltas[name] for name in names]
    fig, ax = plt.subplots(figsize=(7.5, 0.58 * len(names) + 2.0))
    colors = ["#5f6b7a" if value == 0 else PALETTE[1] for value in vals]
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="#333", lw=1.1)
    ax.set_xlabel("WRMSSE delta vs unreconciled (lower is better)")
    all_zero_coherence = all(coherence.get(name) == 0.0 for name in names)
    none_improves = all(value >= 0.0 for value in vals)
    if all_zero_coherence and none_improves:
        title = "Every runnable reconciler is coherent; none improves holdout WRMSSE"
    elif all_zero_coherence:
        title = "Every runnable reconciler is coherent; accuracy effects vary"
    else:
        title = "Reconciliation changes holdout accuracy and coherence"
    ax.set_title(title, loc="left")
    max_abs = max((abs(value) for value in vals), default=0.0) or 0.001
    label_offset = 0.025 * max_abs
    ax.set_xlim(-0.12 * max_abs, 1.58 * max_abs)
    for index, value in enumerate(vals):
        ax.text(
            value + label_offset,
            index,
            f"{value:+.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
        if names[index] in coherence:
            ax.text(
                1.54 * max_abs,
                index,
                f"residual {coherence[names[index]]:.1e}",
                va="center",
                ha="right",
                fontsize=8.2,
                color="#334155",
            )
    ax.invert_yaxis()
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    output = OUT / "reconciliation_delta.png"
    fig.savefig(output)
    plt.close(fig)
    return output


def reconciliation_per_level_deltas(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Return valid holdout RMSSE deltas by level for the Table 3 base model."""
    valid = [
        row
        for row in rows
        if row.get("model") == TABLE_3_BASE_MODEL
        and row.get("fold") == "holdout"
        and row.get("origin_weight_status") != NOT_RECOMPUTABLE_STATUS
    ]
    base_values: dict[int, list[float]] = {}
    for row in valid:
        if row.get("reconciler") != "none" or row.get("rmsse") is None:
            continue
        base_values.setdefault(int(row["level"]), []).append(float(row["rmsse"]))
    base = {level: stats.mean(values) for level, values in base_values.items()}
    expected_levels = set(range(1, 13))
    if set(base) != expected_levels:
        return {}

    result: dict[str, list[float]] = {}
    for reconciler in APPLICABLE_RECONCILERS:
        measured_values: dict[int, list[float]] = {}
        for row in valid:
            if row.get("reconciler") != reconciler or row.get("rmsse") is None:
                continue
            measured_values.setdefault(int(row["level"]), []).append(float(row["rmsse"]))
        measured = {level: stats.mean(values) for level, values in measured_values.items()}
        if set(measured) != expected_levels:
            continue
        result[reconciler] = [measured[level] - base[level] for level in range(1, 13)]
    return result


def fig_reconciliation_by_level(
    rows: list[dict[str, Any]],
    is_sample: bool,
) -> Path | None:
    """Show where reconciliation changes weighted RMSSE across the 12 levels."""
    deltas = reconciliation_per_level_deltas(rows)
    if not deltas:
        return None

    _style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = list(range(1, 13))
    no_op = [
        name
        for name in ("BottomUp", "MinT(wls_struct)")
        if name in deltas and all(value == 0.0 for value in deltas[name])
    ]
    if no_op:
        ax.plot(
            x,
            [0.0] * 12,
            color="#5f6b7a",
            marker="o",
            ms=3.5,
            lw=1.3,
            linestyle=":",
            label=" + ".join(no_op) + " (exact no-op)",
            zorder=4,
        )
    for index, name in enumerate(("MinT(ols)", "MinT(wls_var)")):
        if name not in deltas:
            continue
        ax.plot(
            x,
            deltas[name],
            color=(PALETTE[1], PALETTE[0])[index],
            marker=("o", "s")[index],
            ms=4,
            lw=1.7,
            label=name,
            zorder=5,
        )
    ax.axhline(0.0, color="#333", lw=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_LABELS, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Δ weighted RMSSE vs unreconciled")
    ols = deltas.get("MinT(ols)")
    if ols and max(ols) > 0.0:
        largest_level = max(range(12), key=lambda level: ols[level])
        title = f"MinT(ols) adds its largest holdout error at {LEVEL_FINDING_LABELS[largest_level]}"
    else:
        title = "Reconciliation accuracy effects vary across hierarchy levels"
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    output = OUT / "reconciliation_by_level.png"
    fig.savefig(output)
    plt.close(fig)
    return output


def fig_fold_spread(rows: list[dict], is_sample: bool, models: list[str]) -> Path:
    """Holdout vs 4-fold mean ± std. House rule: never a number without its spread."""
    _style()
    data: list[tuple[str, float, float, float]] = []
    for m in models:
        folds = {
            r["fold"]: r["wrmsse"]
            for r in rows
            if r["model"] == m and r["level"] == 1 and r["reconciler"] == "none"
        }
        roll = [v for k, v in folds.items() if k != "holdout"]
        if not roll or "holdout" not in folds:
            continue
        sd = stats.stdev(roll) if len(roll) > 1 else 0.0
        data.append((m, folds["holdout"], stats.mean(roll), sd))
    data.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 2))
    y = range(len(data))
    errorbar = ax.errorbar(
        [d[2] for d in data],
        list(y),
        xerr=[d[3] for d in data],
        fmt="o",
        ms=4,
        color=PALETTE[0],
        capsize=3,
        capthick=1.2,
        elinewidth=1.4,
        label="4-fold mean ± std",
        zorder=4,
    )
    data_line, cap_lines, bar_collections = errorbar.lines
    if data_line is not None:
        data_line.set_zorder(4)
    for cap in cap_lines:
        cap.set_markeredgewidth(1.2)
        cap.set_zorder(4)
    for collection in bar_collections:
        collection.set_zorder(4)
    ax.scatter(
        [d[1] for d in data],
        list(y),
        marker="D",
        s=16,
        color=PALETTE[1],
        label="holdout",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.margins(x=0.03)
    ax.set_yticks(list(y))
    ax.set_yticklabels([d[0] for d in data], fontsize=8)
    ax.set_xlabel("WRMSSE (lower is better)")
    direct_row = next(
        (row for row in data if row[0] == "LightGBM-Tweedie (direct)"),
        None,
    )
    if (
        direct_row
        and direct_row[1] == min(row[1] for row in data)
        and direct_row[2] == min(row[2] for row in data)
    ):
        title = "Direct LightGBM leads on holdout and rolling origins"
    else:
        title = "Holdout and rolling-origin rankings for measured models"
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    p = OUT / "fold_spread.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def render_figures(config: str, output: Path) -> tuple[list[Path], Path, str, list[str]]:
    """Render every available figure into output and report skipped figure names."""
    global OUT
    cfg = load_workflow(config)
    is_sample = cfg.DATA.DATASET != "m5-full"
    metrics = Path(cfg.RESULTS.METRICS_FILE)
    rec_path = report_companion_path(metrics, "reconciliation")

    rows = figure_rows(metrics, cfg.DATA.DATASET)
    if not rows:
        return [], metrics, cfg.DATA.DATASET, list(PUBLISHED_FIGURES)

    previous_output = OUT
    OUT = output
    OUT.mkdir(parents=True, exist_ok=True)
    models = sorted({r["model"] for r in rows})
    preferred = [
        "AllZeros",
        "SeasonalNaive(7)",
        "ADIDA",
        "CrostonSBA",
        "LightGBM-Tweedie (direct)",
        "LightGBM-Tweedie (recursive)",
        "N-HiTS",
    ]
    ordered = [m for m in preferred if m in models] or models

    skipped: list[str] = []
    try:
        made = [
            fig_results_by_level(rows, is_sample, ordered),
            fig_fold_spread(rows, is_sample, models),
        ]
        gbm = fig_gbm_vs_baseline(rows, is_sample)
        if gbm is None:
            skipped.append("gbm_vs_baseline_by_level.png")
        else:
            made.append(gbm)
        delta = fig_reconciliation_delta(rec_path, is_sample, rows)
        if delta is None:
            skipped.append("reconciliation_delta.png")
        else:
            made.append(delta)
        by_level = fig_reconciliation_by_level(rows, is_sample)
        if by_level is None:
            skipped.append("reconciliation_by_level.png")
        else:
            made.append(by_level)
    finally:
        OUT = previous_output
    return made, metrics, cfg.DATA.DATASET, skipped


def figure_drift(
    committed: Path,
    rendered: Path,
    expected: tuple[str, ...],
) -> list[str]:
    """Return missing or byte-stale figure diagnostics."""
    drift: list[str] = []
    for name in expected:
        published = committed / name
        fresh = rendered / name
        if not published.is_file():
            drift.append(f"missing committed figure: {name}")
        elif not fresh.is_file() or published.read_bytes() != fresh.read_bytes():
            drift.append(f"stale committed figure: {name}")
    return drift


def untracked_published_figures(
    repo_root: Path,
    published_dir: Path,
    expected: tuple[str, ...],
) -> list[str]:
    """Return published figure names that are absent from the Git index."""
    root = repo_root.resolve()
    directory = published_dir if published_dir.is_absolute() else root / published_dir
    relative_dir = directory.resolve().relative_to(root)
    result = subprocess.run(  # noqa: S603
        ["git", "ls-files", "-z", "--", relative_dir.as_posix()],  # noqa: S607
        cwd=root,
        capture_output=True,
        check=True,
    )
    tracked = {path for path in result.stdout.decode("utf-8").split("\0") if path}
    return [
        f"untracked published figure: {name}"
        for name in expected
        if (relative_dir / name).as_posix() not in tracked
    ]


def main(argv: list[str] | None = None) -> int:
    """Render every figure, or fail if committed figures differ from a fresh render."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="cfg/workflow_m5_full.yaml")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="hf-figures-") as temporary:
            rendered = Path(temporary)
            made, metrics, dataset, skipped = render_figures(args.config, rendered)
            expected = (
                PUBLISHED_FIGURES
                if dataset == "m5-full"
                else tuple(sorted(path.name for path in made))
            )
            drift = figure_drift(OUT, rendered, expected)
        if dataset == "m5-full":
            drift.extend(
                untracked_published_figures(
                    Path.cwd(),
                    OUT,
                    expected,
                )
            )
        if skipped and dataset == "m5-full":
            drift.extend(f"fresh render skipped required figure: {name}" for name in skipped)
        if drift:
            for item in drift:
                print(f"FAIL: {item}", file=sys.stderr)
            return 1
        print(f"OK  {len(expected)} committed figures match a fresh render from {metrics}")
        return 0

    made, metrics, dataset, skipped = render_figures(args.config, OUT)
    if not made:
        print(f"FAIL: {metrics} is empty. Run a backtest first.", file=sys.stderr)
        return 1
    print(f"OK  {len(made)} figures from {metrics} (dataset={dataset})")
    for path in made:
        print(f"      {path}  {path.stat().st_size:,} B")
    for name in skipped:
        print(f"    SKIPPED {name}: required measured rows are unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
