#!/usr/bin/env python
"""Regenerate every committed figure from ``reports/metrics.jsonl``.

Appendix A2: this is a Template A repo with no UI, so the visual proof is FIGURES, not
browser screenshots — but the same rule applies. Every image in the README is produced by
this script from the metrics file, so it is **regenerable, not a hand-captured one-off**.
Wired to ``make figures``.

Figures rendered from either fixture dataset are captioned
``fixture data — illustrative only, not a result`` directly on the axes, so a screenshot
of a screenshot still carries the warning.
"""

from __future__ import annotations

import argparse
import statistics as stats
import sys
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

matplotlib.use("Agg")  # never plt.show(); this must work headless in CI
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfg.schema import load_workflow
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
PALETTE = ["#0b3d91", "#7a1f1f", "#14532d", "#8a5a00", "#4b2e83", "#0f6f7a"]
TABLE_3_BASE_MODEL = "LightGBM-Tweedie (direct)"
APPLICABLE_RECONCILERS = ("BottomUp", "MinT(ols)", "MinT(wls_struct)", "MinT(wls_var)")
FOLD_SPREAD_TICKS = (0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0)
FOLD_SPREAD_TICK_LABELS = ("0.6", "0.8", "1.0", "1.5", "2", "3", "5")
FOLD_SPREAD_XLIM = (0.56, 5.8)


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
            "fixture data — illustrative only, not a result",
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


def fig_results_by_level(rows: list[dict], is_sample: bool, models: list[str]) -> Path:
    """Per-level WRMSSE for every model that has holdout data."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = range(1, 13)
    plotted = 0
    for m in models:
        vals = per_level(rows, m, "holdout")
        if not any(v is not None for v in vals):
            continue
        ax.plot(x, vals, marker="o", ms=3.5, lw=1.6, label=m, color=PALETTE[plotted % len(PALETTE)])
        plotted += 1
    ax.set_xticks(list(x))
    ax.set_xticklabels(LEVEL_LABELS, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("weighted RMSSE (lower is better)")
    ax.set_title("Per-level weighted RMSSE on the holdout — all 12 M5 levels", loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncols=2)
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    p = OUT / "results_by_level.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_gbm_vs_baseline(rows: list[dict], is_sample: bool) -> Path:
    """The headline comparison, per level."""
    _style()
    gbm = per_level(rows, "LightGBM-Tweedie (direct)", "holdout")
    base = per_level(rows, "SeasonalNaive(7)", "holdout")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = list(range(1, 13))
    w = 0.4
    ax.bar(
        [i - w / 2 for i in x],
        [b or 0 for b in base],
        w,
        label="SeasonalNaive(7)",
        color=PALETTE[0],
    )
    ax.bar(
        [i + w / 2 for i in x],
        [g or 0 for g in gbm],
        w,
        label="LightGBM-Tweedie (direct)",
        color=PALETTE[2],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_LABELS, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("weighted RMSSE (lower is better)")
    ax.set_title("LightGBM-Tweedie vs SeasonalNaive(7), per level, holdout", loc="left")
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
    rows = read_jsonl(path)
    deltas = {
        row["reconciler"]: float(row["delta_vs_base"])
        for row in rows
        if row.get("model") == TABLE_3_BASE_MODEL
        and row.get("fold") == "holdout"
        and row.get("reconciler") in APPLICABLE_RECONCILERS
        and row.get("delta_vs_base") is not None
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
    ax.set_title(
        f"Reconciliation effect for {TABLE_3_BASE_MODEL}, holdout",
        loc="left",
    )
    max_abs = max((abs(value) for value in vals), default=0.0) or 0.001
    label_offset = 0.025 * max_abs
    ax.set_xlim(-0.12 * max_abs, 1.18 * max_abs)
    for index, value in enumerate(vals):
        ax.text(
            value + label_offset,
            index,
            f"{value:+.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    ax.invert_yaxis()
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    output = OUT / "reconciliation_delta.png"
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
    ax.set_xlim(FOLD_SPREAD_XLIM)
    ax.xaxis.set_major_locator(FixedLocator(FOLD_SPREAD_TICKS))
    ax.xaxis.set_major_formatter(FixedFormatter(FOLD_SPREAD_TICK_LABELS))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(list(y))
    ax.set_yticklabels([d[0] for d in data], fontsize=8)
    ax.set_xlabel("WRMSSE (lower is better)")
    ax.set_title("Holdout vs rolling-origin spread, every model", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _sample_warning(ax, is_sample)
    fig.tight_layout()
    p = OUT / "fold_spread.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main(argv: list[str] | None = None) -> int:
    """Render every figure. Exits 0 even if some are skipped for missing data."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="cfg/workflow_m5_full.yaml")
    args = ap.parse_args(argv)

    cfg = load_workflow(args.config)
    is_sample = cfg.DATA.DATASET != "m5-full"
    metrics = Path(cfg.RESULTS.METRICS_FILE)
    rec_path = report_companion_path(metrics, "reconciliation")

    rows = read_jsonl(metrics)
    if not rows:
        print(f"FAIL: {metrics} is empty — run a backtest first.", file=sys.stderr)
        return 1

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

    made = [
        fig_results_by_level(rows, is_sample, ordered),
        fig_gbm_vs_baseline(rows, is_sample),
        fig_fold_spread(rows, is_sample, models),
    ]
    delta = fig_reconciliation_delta(rec_path, is_sample, rows)
    if delta:
        made.append(delta)

    print(f"OK  {len(made)} figures from {metrics} (dataset={cfg.DATA.DATASET})")
    for p in made:
        print(f"      {p}  {p.stat().st_size:,} B")
    if not delta:
        print(f"    SKIPPED reconciliation_delta.png — no scored rows in {rec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
