#!/usr/bin/env python
"""Regenerate the README's Repository Structure tree from the filesystem.

Same principle as the results tables: if it is in the README it is generated, so it
cannot drift. The tree lives between ``<!-- TABLE:tree -->`` markers and
``--check`` exits non-zero when the committed tree no longer matches reality.

Annotations are a hand-maintained mapping from path to comment, which is the only part a
human is allowed to write; the structure comes from tracked and visible non-ignored files.
"""

from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MARKER = "tree"

# Directories shown collapsed with a count rather than file by file.
COLLAPSE = {"docs/adr", "docs/diagrams", "reports/figures", "data/synthetic", ".github/workflows"}

ANNOTATIONS: dict[str, str] = {
    "README.md": "single narrative entrypoint; every table is GENERATED",
    "LICENSE": "MIT + NOTE: code only, not the M5 data",
    "Makefile": (
        "setup|data|hierarchy|backtest|gbm|reconcile|report|figures|figures-check|test|verify|all"
    ),
    "pyproject.toml": "uv-managed, requires-python >=3.12, ruff+mypy+pytest config",
    "uv.lock": "committed exact resolution",
    ".python-version": "3.12",
    "00_prepare_data.py": "shim -> datasets/prepare.py",
    "01_build_hierarchy.py": "shim -> hierarchy/build.py  (S, weights, PARITY GATE)",
    "02_backtest_baselines.py": "shim -> backtest/engine.py",
    "03_train_gbm.py": "shim -> models/gbm.py",
    "04_train_deep.py": "registry-driven DLinear, N-HiTS, PatchTST, and MambaSSM entrypoint",
    "05_reconcile.py": "shim -> reconciliation/run.py",
    "cfg": "ALL configuration, ZERO code",
    "cfg/schema.py": "Pydantic models; a typo fails at LOAD, not hour 2",
    "cfg/hierarchy_m5.yaml": "the 12 levels declared as DATA",
    "cfg/model_registry.yaml": "validated architecture identity, training, and search contract",
    "datasets": "raw file -> model input. No model logic, no metrics.",
    "datasets/panel.py": "unique_id = item_id||'_'||store_id lives HERE",
    "datasets/folds.py": "index math ONLY; no data access",
    "hierarchy": "the 12-level structure",
    "hierarchy/summing_matrix.py": "scipy CSR 42,840 x 30,490, 365,880 nnz, never dense",
    "hierarchy/weights.py": "official weights recomputed + VERIFIED to 5.0e-13",
    "features": "leak-safe: every function takes an explicit cutoff_day",
    "metrics": "stateful accumulators. Never reads a file.",
    "metrics/scaling.py": "RMSSE denominator: TRAIN-ONLY, from first non-zero sale",
    "metrics/wrmsse.py": "per-series -> per-level weighted -> UNWEIGHTED mean of 12",
    "models": "BASE forecasters only. No reconciliation, no metrics, no CV.",
    "models/protocols.py": "the Forecaster Protocol; mypy --strict enforced",
    "models/gbm.py": "global LightGBM, objective=tweedie, direct AND recursive",
    "models/deep.py": "shared NeuralForecast adapter + mambapy state-space adapter",
    "reconciliation": "coherence layer, same Protocol shape as a model",
    "reconciliation/bottom_up.py": "own ~30-line implementation used for parity checks",
    "reconciliation/coherence.py": "asserts ||S y_b - y_a||inf at RUNTIME",
    "backtest": "rolling-origin driver, restartable per fold",
    "backtest/leakage.py": "sentinel injector: test AND live assertion",
    "utils": "runs, provenance, logging, seeding, memory guard, plots",
    "utils/resources.py": "peak-RSS sampler + HARD 20 GB guard",
    "utils/tracking.py": "local MLflow and resumable Optuna tracking",
    "scripts": "download, local sample, synthetic fixture, tables, figures, verifier",
    "tests": "MIRRORS the source tree",
    "reports": "generated docs + bounded machine-readable measurement sources",
    "reports/metrics.jsonl": "general full-panel measurements outside the architecture archive",
    "reports/architecture_bakeoff_leaderboard.json": "generated compact multi-seed summary",
    "reports/architecture_bakeoff_measurements.jsonl": "bounded full-panel bakeoff evidence",
    "docs": "architecture, ADRs, diagrams, PROGRESS",
    "data": "M5 local-only; synthetic/ is the committed offline fixture",
}


def visible_files() -> list[str]:
    """Every tracked or visible non-ignored path, sorted."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        capture_output=True,
        check=True,
    )
    return sorted(path for path in out.stdout.decode("utf-8").split("\0") if path)


def build_tree(files: list[str]) -> str:
    """Render an annotated ASCII tree, collapsing the directories in ``COLLAPSE``."""
    nodes: dict[str, set[str]] = {"": set()}
    collapsed_counts: dict[str, int] = dict.fromkeys(COLLAPSE, 0)

    for f in files:
        parts = f.split("/")
        owner = next((c for c in COLLAPSE if f.startswith(c + "/")), None)
        if owner:
            collapsed_counts[owner] += 1
            parts = owner.split("/")
        for i in range(len(parts)):
            parent = "/".join(parts[:i])
            child = "/".join(parts[: i + 1])
            nodes.setdefault(parent, set()).add(child)
            nodes.setdefault(child, set())

    lines = ["Hierarchical-Forecasting/"]

    def walk(parent: str, prefix: str) -> None:
        children = sorted(nodes.get(parent, ()), key=lambda p: (bool(nodes.get(p)), p))
        for i, child in enumerate(children):
            last = i == len(children) - 1
            name = child.split("/")[-1]
            is_dir = bool(nodes.get(child)) or child in COLLAPSE
            label = name + "/" if is_dir else name
            if child in COLLAPSE:
                label += f"  ({collapsed_counts[child]} files)"
            note = ANNOTATIONS.get(child, "")
            stem = f"{prefix}{'└── ' if last else '├── '}{label}"
            lines.append(f"{stem:<52}{('# ' + note) if note else ''}".rstrip())
            if is_dir and child not in COLLAPSE:
                walk(child, prefix + ("    " if last else "│   "))

    walk("", "")
    return "```text\n" + "\n".join(lines) + "\n```"


def main(argv: list[str] | None = None) -> int:
    """Render or check the README tree."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args(argv)

    from scripts.check_results_table import replace_region

    body = build_tree(visible_files())
    target = Path("README.md")
    original = target.read_text(encoding="utf-8")
    if f"<!-- TABLE:{MARKER} -->" not in original:
        print(f"SKIP: README.md has no <!-- TABLE:{MARKER} --> marker")
        return 0
    updated = replace_region(original, MARKER, body)

    if updated == original:
        print("OK  README tree matches the filesystem")
        return 0
    if args.render:
        target.write_text(updated, encoding="utf-8")
        print("RENDERED README.md tree")
        return 0
    print(
        "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile="README.md (on disk)",
                tofile="README.md (from visible repository files)",
                lineterm="",
                n=1,
            )
        )
    )
    print(
        "\nFAIL: the README tree is stale. Run: python scripts/check_tree.py --render",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
