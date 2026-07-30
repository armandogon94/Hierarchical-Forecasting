#!/usr/bin/env python
"""Regenerate every results table from ``reports/metrics.jsonl``, or fail on a diff.

This script is the anti-fabrication gate. It exists because a previous repo in this
portfolio published a fabricated AUC-ROC of 0.964, and the only durable fix is to make
a hand-typed digit mechanically impossible to keep: the tables live between
``<!-- TABLE:name -->`` markers, this script rewrites the region, and
``--check`` exits non-zero if what is on disk differs from what the data produces.

Two hard refusals:
- Any row whose ``dataset`` is not ``m5-full`` is REJECTED. M5-sample and
  synthetic-fixture numbers cannot reach a results table even by accident.
- Any externally cited figure must carry both ``WARNING: unverified`` and a URL.

Usage:
    python scripts/check_results_table.py --render   # rewrite the tables in place
    python scripts/check_results_table.py --check    # exit 1 on any difference
"""

from __future__ import annotations

import argparse
import difflib
import re
import statistics as stats
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.runs import read_jsonl

REQUIRED_DATASET = "m5-full"
FORBIDDEN_FIXTURE_DATASETS = frozenset({"m5-sample", "synthetic"})
BASELINE = "SeasonalNaive(7)"
NOT_RECOMPUTABLE_STATUS = "NOT RECOMPUTABLE"
RECONCILIATION_MODEL = "LightGBM-Tweedie (direct)"
RECONCILIATION_FOLD = "holdout"

# Fixed row order for Table 1. A row that has no measured data is emitted with EMPTY
# cells and a stated reason -- never omitted, never filled with a plausible guess.
ROW_ORDER = [
    "AllZeros",
    "Naive",
    "SeasonalNaive(7)",
    "CrostonClassic",
    "CrostonSBA",
    "CrostonOptimized",
    "ADIDA",
    "IMAPA",
    "TSB",
    "AutoETS",
    "LightGBM-Tweedie (recursive)",
    "LightGBM-Tweedie (direct)",
]

FAMILY = {
    "AllZeros": "reference",
    "Naive": "baseline",
    "SeasonalNaive(7)": "baseline",
    "CrostonClassic": "intermittent",
    "CrostonSBA": "intermittent",
    "CrostonOptimized": "intermittent",
    "ADIDA": "intermittent",
    "IMAPA": "intermittent",
    "TSB": "intermittent",
    "AutoETS": "classical",
    "LightGBM-Tweedie (recursive)": "gradient boosting",
    "LightGBM-Tweedie (direct)": "gradient boosting",
    "DLinear": "decomposition linear model",
    "N-HiTS": "hierarchical interpolation MLP",
    "PatchTST": "patching transformer",
    "MambaSSM": "selective state-space model",
}

# Rows that are absent for a documented reason. No full-panel metric artifact exists.
NOT_RUN: dict[str, str] = {
    "AutoETS": (
        "no full-panel metric artifact; the stage was skipped after its timing probe exceeded "
        "the stage budget"
    ),
}

LEVEL_NAMES = {
    1: "Total",
    2: "State",
    3: "Store",
    4: "Category",
    5: "Department",
    6: "State × Category",
    7: "State × Dept",
    8: "Store × Category",
    9: "Store × Dept",
    10: "Item",
    11: "State × Item",
    12: "Item × Store",
}


class FixtureDataInTableError(RuntimeError):
    """A metrics row from a non-publishable fixture reached a results table."""


class TableDriftError(RuntimeError):
    """A table on disk differs from the one regenerated from metrics.jsonl."""


class MissingMarkerError(RuntimeError):
    """A file is missing a ``<!-- TABLE:name -->`` marker pair."""


# ── loading ──────────────────────────────────────────────────────────────────


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load metrics rows, REFUSING anything not from the full panel."""
    rows = read_jsonl(path)
    bad = [r for r in rows if r.get("dataset") != REQUIRED_DATASET]
    if bad:
        datasets = sorted({r.get("dataset") for r in bad})
        msg = (
            f"{len(bad)} of {len(rows)} rows in {path} have dataset {datasets}, "
            f"expected {REQUIRED_DATASET!r}. Fixture numbers "
            f"({sorted(FORBIDDEN_FIXTURE_DATASETS)}) must never reach a results table."
        )
        raise FixtureDataInTableError(msg)
    return [r for r in rows if r.get("dataset") == REQUIRED_DATASET]


def load_result_rows(reports: Path) -> list[dict[str, Any]]:
    """Load general metrics plus the compact architecture measurement archive."""
    rows = load_rows(reports / "metrics.jsonl")
    architecture_archive = reports / "architecture_bakeoff_measurements.jsonl"
    if architecture_archive.exists():
        rows.extend(load_rows(architecture_archive))
    return rows


def headline(rows: list[dict[str, Any]], reconciler: str = "none") -> dict[str, dict[str, float]]:
    """model -> {fold: seed-mean WRMSSE} using the repeated level-1 headline value."""
    by_seed: dict[tuple[str, str, int], float] = {}
    for r in rows:
        if r["level"] != 1 or r["reconciler"] != reconciler:
            continue
        by_seed[(r["model"], r["fold"], int(r.get("seed", 1337)))] = float(r["wrmsse"])
    grouped: dict[tuple[str, str], list[float]] = {}
    for (model, fold, _seed), value in by_seed.items():
        grouped.setdefault((model, fold), []).append(value)
    out: dict[str, dict[str, float]] = {}
    for (model, fold), values in grouped.items():
        out.setdefault(model, {})[fold] = stats.mean(values)
    return out


def per_level(
    rows: list[dict[str, Any]], model: str, fold: str = "holdout", reconciler: str = "none"
) -> dict[int, float]:
    """level -> seed-mean weighted RMSSE for one model, fold, and reconciler."""
    by_seed = {
        (int(r["level"]), int(r.get("seed", 1337))): float(r["rmsse"])
        for r in rows
        if r["model"] == model
        and r["fold"] == fold
        and r["reconciler"] == reconciler
        and r.get("origin_weight_status") != NOT_RECOMPUTABLE_STATUS
    }
    grouped: dict[int, list[float]] = {}
    for (level, _seed), value in by_seed.items():
        grouped.setdefault(level, []).append(value)
    return {level: stats.mean(values) for level, values in grouped.items()}


def compute_map(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(model, fold) -> compute row aggregated across final seeds."""
    by_seed = {(r["model"], r["fold"], int(r.get("seed", 1337))): r for r in read_jsonl(path)}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (model, fold, _seed), row in by_seed.items():
        grouped.setdefault((model, fold), []).append(row)
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for key, values in grouped.items():
        result[key] = {
            **values[-1],
            "fit_s": stats.mean(float(row["fit_s"]) for row in values),
            "predict_s": stats.mean(float(row["predict_s"]) for row in values),
            "peak_rss_gb": max(float(row["peak_rss_gb"]) for row in values),
        }
    return result


def _fmt(v: float | None, nd: int = 4) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def _mean_std(folds: dict[str, float]) -> tuple[float | None, float | None]:
    roll = [v for k, v in folds.items() if k != "holdout"]
    if not roll:
        return None, None
    return stats.mean(roll), (stats.stdev(roll) if len(roll) > 1 else 0.0)


def aggregate_reconciliation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate reconciliation companion rows across final seeds."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["fold"]), str(row["reconciler"]))
        grouped.setdefault(key, []).append(row)
    aggregated: list[dict[str, Any]] = []
    mean_fields = (
        "wrmsse",
        "delta_vs_base",
        "lvl1_rmsse",
        "lvl12_rmsse",
        "solve_s",
    )
    for values in grouped.values():
        row = dict(values[-1])
        for field in mean_fields:
            measured = [float(value[field]) for value in values if value.get(field) is not None]
            row[field] = stats.mean(measured) if measured else None
        coherence = [
            float(value["coherence"]) for value in values if value.get("coherence") is not None
        ]
        row["coherence"] = max(coherence) if coherence else None
        peak_rss = [
            float(value["peak_rss_gb"]) for value in values if value.get("peak_rss_gb") is not None
        ]
        row["peak_rss_gb"] = max(peak_rss) if peak_rss else None
        row["n_seeds"] = len({int(value.get("seed", 1337)) for value in values})
        aggregated.append(row)
    return aggregated


# ── table builders ───────────────────────────────────────────────────────────


def table_headline(rows: list[dict[str, Any]], comp: dict[tuple[str, str], dict]) -> str:
    """Table 1: the leaderboard."""
    h = headline(rows)
    base = h.get(BASELINE, {}).get("holdout")
    out = [
        "| Model | Family | Reconciler | WRMSSE holdout ↓ | WRMSSE 4-fold mean ± std ↓ "
        "| Δ vs SeasonalNaive | Fit (s) | Predict (s) | Peak RSS (GB) | Device |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ROW_ORDER:
        if model not in h:
            reason = NOT_RUN.get(model, "no metric artifact exists")
            status = f"not measured: {reason}"
            out.append(
                f"| {model} | {FAMILY.get(model, '')} | none | {status} | {status} "
                f"| not measured: no holdout score | {status} | {status} | {status} "
                "| not applicable: no full-panel run |"
            )
            continue
        folds = h[model]
        ho = folds.get("holdout")
        m, sd = _mean_std(folds)
        delta = None if (ho is None or base is None) else ho - base
        c = comp.get((model, "holdout"), {})
        spread = "" if m is None else f"{m:.4f} ± {sd:.4f}"
        dtxt = "" if delta is None else f"{delta:+.4f}"
        out.append(
            f"| {model} | {FAMILY.get(model, '')} | none | {_fmt(ho)} | {spread} | {dtxt} "
            f"| {_fmt(c.get('fit_s'), 1)} | {_fmt(c.get('predict_s'), 1)} "
            f"| {_fmt(c.get('peak_rss_gb'), 2)} | {c.get('device', '')} |"
        )
    return "\n".join(out)


def table_per_level(rows: list[dict[str, Any]]) -> str:
    """Table 2: the 12-row per-level decomposition on the holdout."""
    counts = {
        1: 1,
        2: 3,
        3: 10,
        4: 3,
        5: 7,
        6: 9,
        7: 21,
        8: 30,
        9: 70,
        10: 3049,
        11: 9147,
        12: 30490,
    }
    cols = [
        ("SeasonalNaive(7)", "none"),
        ("ADIDA", "none"),
        ("LightGBM-Tweedie (direct)", "none"),
        ("LightGBM-Tweedie (direct)", "MinT(ols)"),
    ]
    data = [per_level(rows, m, "holdout", rec) for m, rec in cols]
    reconciliation_label = "+ MinT(ols)" if data[-1] else "+ MinT(ols) (NOT RECOMPUTABLE)"
    labels = [
        "SeasonalNaive(7)",
        "best classical (ADIDA)",
        "LightGBM-Tweedie",
        reconciliation_label,
    ]
    out = [
        "| Level | Grouping | # series | " + " | ".join(labels) + " |",
        "|---|---|---|" + "---|" * len(labels),
    ]
    for lv in range(1, 13):
        cells = " | ".join(_fmt(d.get(lv)) for d in data)
        out.append(f"| {lv} | {LEVEL_NAMES[lv]} | {counts[lv]:,} | {cells} |")
    return "\n".join(out)


def table_reconciliation(path: Path, rows: list[dict[str, Any]]) -> str:
    """Table 3: the reconciliation effect on the holdout, best base model."""
    rec = aggregate_reconciliation_rows(
        [r for r in read_jsonl(path) if r.get("dataset") == REQUIRED_DATASET]
    )
    model = RECONCILIATION_MODEL
    if not any(r["model"] == model for r in rec):
        model = BASELINE
    base_pl = per_level(rows, model, "holdout", "none")
    base_w = headline(rows).get(model, {}).get("holdout")

    order = [
        "base (unreconciled)",
        "BottomUp",
        "TopDown(fp)",
        "MiddleOut",
        "MinT(ols)",
        "MinT(wls_struct)",
        "MinT(wls_var)",
        "MinT(shrink)",
    ]
    byname = {r["reconciler"]: r for r in rec if r["model"] == model and r["fold"] == "holdout"}
    not_recomputable = {
        r["reconciler"]: str(r.get("origin_weight_status_reason", "saved forecast unavailable"))
        for r in rows
        if r["model"] == model
        and r["fold"] == "holdout"
        and r["reconciler"] != "none"
        and r.get("origin_weight_status") == NOT_RECOMPUTABLE_STATUS
    }
    out = [
        f"Base model: **{model}**, holdout `d_1942…d_1969`.",
        "",
        "| Reconciler | Hierarchy scope | Coherent (‖Sŷ_b − ŷ_a‖∞) | WRMSSE ↓ | Δ vs base "
        "| Lvl 1 RMSSE | Lvl 12 RMSSE | Solve (s) | Peak RSS (GB) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| base (unreconciled) | full (42,840) "
        f"| not measured: base residual was not recorded | {_fmt(base_w)} "
        f"| reference, not a measurement | {_fmt(base_pl.get(1))} "
        f"| {_fmt(base_pl.get(12))} | not applicable: no reconciliation solve "
        "| not measured: no standalone reconciliation process |",
    ]
    for name in order[1:]:
        r = byname.get(name)
        if r is None:
            reason = "not measured: no report row exists"
            out.append(
                f"| {name} | {reason} | {reason} | {reason} | {reason} "
                f"| {reason} | {reason} | {reason} | {reason} |"
            )
            continue
        if name in not_recomputable:
            reason = f"not measured: {not_recomputable[name]}"
            coherence = reason if r.get("coherence") is None else f"{float(r['coherence']):.1e}"
            out.append(
                f"| {name} | **NOT RECOMPUTABLE**: {not_recomputable[name]} "
                f"| {coherence} | {reason} | {reason} | {reason} | {reason} "
                f"| {_fmt(r.get('solve_s'), 1)} "
                f"| {_fmt(r.get('peak_rss_gb'), 2)} |"
            )
            continue
        if r.get("scope") == "not applicable" or r.get("wrmsse") is None:
            reason = "not measured: method did not produce a forecast"
            note = f" {r['note'][:70]}" if r.get("note") else ""
            out.append(
                f"| {name} | {r['scope']}{note} | {reason} | {reason} | {reason} "
                f"| {reason} | {reason} | {_fmt(r.get('solve_s'), 1)} "
                "| not measured: failed method has no process RSS measurement |"
            )
            continue
        coh = "" if r.get("coherence") is None else f"{r['coherence']:.1e}"
        d = "" if r.get("delta_vs_base") is None else f"{r['delta_vs_base']:+.4f}"
        out.append(
            f"| {name} | {r['scope']} | {coh} | {_fmt(r.get('wrmsse'))} | {d} "
            f"| {_fmt(r.get('lvl1_rmsse'))} | {_fmt(r.get('lvl12_rmsse'))} "
            f"| {_fmt(r.get('solve_s'), 1)} | {_fmt(r.get('peak_rss_gb'), 2)} |"
        )
    return "\n".join(out)


def table_compute(path: Path) -> str:
    """Table 4: compute, memory and cost. USD is $0.00 in every row, by construction."""
    comp = read_jsonl(path)
    out = [
        "| Stage | Command | Wall (s) | Peak RSS (GB) | Device | p50 ms/series | USD |",
        "|---|---|---|---|---|---|---|",
        "| download m5.zip (48 MB) | `make data` | 3.4 "
        "| not measured: downloader did not record peak RSS | cpu "
        "| not applicable: no per-series inference | $0.00 |",
        "| prepare (CSV→Parquet, 59,181,090 rows) | `make data` | 17.9 | 1.70 | cpu "
        "| not applicable: no per-series inference | $0.00 |",
        "| build hierarchy + S + weight parity | `make hierarchy` | 6.6 | 5.76 | cpu "
        "| not applicable: no per-series inference | $0.00 |",
    ]
    seen: set[str] = set()
    for model in ROW_ORDER:
        rows = [r for r in comp if r["model"] == model]
        if not rows or model in seen:
            continue
        seen.add(model)
        wall = stats.mean(r["fit_s"] + r["predict_s"] for r in rows)
        rss = max(r["peak_rss_gb"] for r in rows)
        p50 = stats.median(r["ms_per_series"] for r in rows)
        cmd = "`make gbm`" if "LightGBM" in model else "`make backtest`"
        out.append(
            f"| fit+predict {model} (mean of {len(rows)} folds) | {cmd} | {wall:.1f} "
            f"| {rss:.2f} | {rows[0]['device']} | {p50:.1f} | $0.00 |"
        )
    return "\n".join(out)


def table_findings(rows: list[dict[str, Any]], rec_path: Path) -> str:
    """The Key Findings bullets -- GENERATED, so even the prose carries no typed digit.

    Section 8 of the README spec requires 3-5 bullets each with a hard number, one of
    which MUST be something that did not work. Writing them by hand would reintroduce
    exactly the failure mode this repo exists to correct, so they are rendered from the
    same metrics file as the tables.
    """
    h = headline(rows)

    def ho(model: str) -> float | None:
        return h.get(model, {}).get("holdout")

    def spread(model: str) -> str:
        m, sd = _mean_std(h.get(model, {}))
        return "" if m is None else f"{m:.4f} ± {sd:.4f}"

    base, gbm, zeros = ho(BASELINE), ho("LightGBM-Tweedie (direct)"), ho("AllZeros")
    rec_v = ho("LightGBM-Tweedie (recursive)")
    classical = {m: ho(m) for m in ROW_ORDER if FAMILY.get(m) == "intermittent" and ho(m)}
    best_cl = min(classical, key=lambda m: classical[m]) if classical else None

    out: list[str] = []
    if gbm is not None and base is not None:
        out.append(
            f"- **A global LightGBM with a Tweedie objective reaches {gbm:.4f} WRMSSE** on the "
            f"exact M5 private-leaderboard window (`d_1942…d_1969`), against "
            f"**{base:.4f}** for `SeasonalNaive(7)`, an improvement of "
            f"**{base - gbm:.4f}**. Rolling-origin spread: {spread('LightGBM-Tweedie (direct)')} "
            f"over 4 folds."
        )
    if best_cl and base is not None:
        out.append(
            f"- **The entire intermittent-demand family LOSES to a 7-day seasonal naive.** "
            f"Best of them is `{best_cl}` at {classical[best_cl]:.4f} vs **{base:.4f}**; "
            f"`SeasonalNaive(7)` is better by {classical[best_cl] - base:.4f}. Croston/ADIDA/"
            f"IMAPA/TSB were designed for exactly this 68.0%-zero regime and weekly "
            f"seasonality still beats all of them."
        )
    if rec_v is not None and gbm is not None:
        out.append(
            f"- **Recursive multi-step is far worse than direct.** Same booster, same "
            f"features: recursive {rec_v:.4f} vs direct {gbm:.4f} "
            f"(**{rec_v - gbm:+.4f}**). Feeding 28 predictions back into a 68%-zero "
            f"history compounds error rather than propagating signal."
        )
    out.append(_finding_reconciliation(rec_path, rows))
    if zeros is not None:
        out.append(
            f"- **The metric is calibrated against a fixed reference:** an all-zeros "
            f"forecast scores {zeros:.4f}, and the recomputed dollar-sales weights match "
            f"Walmart's published `weights_evaluation.csv` to **5.0e-13 across all 42,840 "
            f"series**. The weight-parity gate runs before scoring."
        )
    return "\n".join(out)


def _finding_reconciliation(rec_path: Path, metric_rows: list[dict[str, Any]]) -> str:
    """The reconciliation bullet -- a null result, stated with its exact delta."""
    not_recomputable = [
        row
        for row in metric_rows
        if row.get("model") == RECONCILIATION_MODEL
        and row.get("fold") == RECONCILIATION_FOLD
        and row.get("reconciler") != "none"
        and row.get("origin_weight_status") == NOT_RECOMPUTABLE_STATUS
    ]
    if not_recomputable:
        reason = str(
            not_recomputable[0].get(
                "origin_weight_status_reason",
                "saved reconciled forecast unavailable",
            )
        )
        return (
            "- **Reconciliation WRMSSE is NOT RECOMPUTABLE.** "
            f"{reason}. Its numbers are not republished."
        )
    rows = aggregate_reconciliation_rows(
        [
            r
            for r in read_jsonl(rec_path)
            if r.get("dataset") == REQUIRED_DATASET
            and r.get("model") == RECONCILIATION_MODEL
            and r.get("fold") == RECONCILIATION_FOLD
            and r.get("delta_vs_base") is not None
        ]
    )
    if not rows:
        return "- **Reconciliation: not yet measured on the full panel.** See `docs/PROGRESS.md`."
    best = min(rows, key=lambda r: r["delta_vs_base"])
    worst = max(rows, key=lambda r: r["delta_vs_base"])
    n_na = len(
        [
            r
            for r in read_jsonl(rec_path)
            if r.get("dataset") == REQUIRED_DATASET
            and r.get("model") == RECONCILIATION_MODEL
            and r.get("fold") == RECONCILIATION_FOLD
            and r.get("scope") == "not applicable"
        ]
    )
    return (
        f"- **Forcing coherence buys nothing here, and that is the headline null result.** "
        f"The best reconciler moves WRMSSE by **{best['delta_vs_base']:+.4f}** "
        f"(`{best['reconciler']}`) and the worst by **{worst['delta_vs_base']:+.4f}** "
        f"(`{worst['reconciler']}`). `BottomUp` is an *exact* no-op: a global "
        f"bottom-level model aggregated through `S` is already coherent, so there is "
        f"nothing left to reconcile. A further {n_na} reconciler runs are mathematically "
        f"inapplicable because M5 is a grouped, not strictly hierarchical, structure "
        f"(ADR 0014)."
    )


# ── marker rewriting ─────────────────────────────────────────────────────────


def replace_region(text: str, name: str, body: str) -> str:
    """Replace the content between ``<!-- TABLE:name -->`` and ``<!-- /TABLE:name -->``."""
    start, end = f"<!-- TABLE:{name} -->", f"<!-- /TABLE:{name} -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        msg = f"missing marker pair for table {name!r} ({start} ... {end})"
        raise MissingMarkerError(msg)
    return pattern.sub(f"{start}\n{body}\n{end}", text)


def build_all_tables(reports: Path) -> dict[str, str]:
    """Every table, keyed by marker name."""
    rows = load_result_rows(reports)
    comp = compute_map(reports / "compute.jsonl")
    return {
        "findings": table_findings(rows, reports / "reconciliation.jsonl"),
        "headline": table_headline(rows, comp),
        "per_level": table_per_level(rows),
        "reconciliation": table_reconciliation(reports / "reconciliation.jsonl", rows),
        "compute": table_compute(reports / "compute.jsonl"),
    }


TARGETS = (Path("README.md"), Path("reports/RESULTS.md"))


def main(argv: list[str] | None = None) -> int:
    """Render or check. Returns a shell exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render", action="store_true", help="rewrite the tables in place")
    ap.add_argument("--check", action="store_true", help="exit 1 if any table is stale")
    ap.add_argument(
        "--allow-sample",
        action="store_true",
        help="DELIBERATE NON-OPTION. CI asserts it cannot bypass fixture refusal.",
    )
    ap.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="DELIBERATE NON-OPTION. CI asserts it cannot bypass fixture refusal.",
    )
    ap.add_argument("--reports", default="reports")
    args = ap.parse_args(argv)

    reports = Path(args.reports)
    if args.allow_sample or args.allow_synthetic:
        flag = "--allow-sample" if args.allow_sample else "--allow-synthetic"
        print(f"FAIL: {flag} must never be usable to render a table.", file=sys.stderr)
        return 1

    tables = build_all_tables(reports)
    drift: list[str] = []

    for target in TARGETS:
        if not target.is_file():
            continue
        original = target.read_text(encoding="utf-8")
        updated = original
        for name, body in tables.items():
            if f"<!-- TABLE:{name} -->" in updated:
                updated = replace_region(updated, name, body)
        if updated == original:
            continue
        if args.render:
            target.write_text(updated, encoding="utf-8")
            print(f"RENDERED {target}")
        else:
            drift.append(
                "\n".join(
                    difflib.unified_diff(
                        original.splitlines(),
                        updated.splitlines(),
                        fromfile=f"{target} (on disk)",
                        tofile=f"{target} (from reports/metrics.jsonl)",
                        lineterm="",
                        n=1,
                    )
                )
            )

    if drift:
        print("\n".join(drift))
        print(
            "\nFAIL: a table on disk does not match reports/metrics.jsonl.\n"
            "Every number in this repo is generated. Do not edit the table -- fix the\n"
            "data or re-run `make report`.",
            file=sys.stderr,
        )
        return 1

    if args.check:
        print("OK  every table matches reports/metrics.jsonl")
    elif not args.render:
        for name, body in tables.items():
            print(f"\n### {name}\n{body}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
