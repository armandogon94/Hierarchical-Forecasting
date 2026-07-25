#!/usr/bin/env python
"""Rebuild the committed-sample Parquets from the ungated Nixtla mirror of M5.

WHY THIS EXISTS
---------------
The seven files under ``data/sample/`` used to be committed to git. They are a seeded
200-item subset of the real M5 competition data -- genuine Walmart item ids, the real
M5 calendar (``wm_yr_wk``, SNAP flags), and real unit sales. M5 is (c) Walmart and was
released under Kaggle competition rules that do not grant redistribution, so committing
them was a licence violation regardless of how small the slice was. ``MANIFEST.json``
said so itself.

They are now gitignored and rebuilt on demand by this script. Nothing about the test
suite or CI changes except that ``make sample`` has to run once first.

USAGE
    uv run python scripts/fetch_sample.py            # rebuild into data/sample/
    uv run python scripts/fetch_sample.py --check    # verify without writing

The mirror is ungated: no Kaggle account, no token, no competition acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "data" / "sample"
RAW = REPO / "data" / "raw" / "m5"

# Seeded subset parameters -- these define the sample and must not drift, because
# every published number in reports/ was computed from exactly this slice.
SEED = 1337
N_ITEMS = 200
N_DAYS = 800

EXPECTED = [
    "items.parquet",
    "calendar.parquet",
    "sales_long.parquet",
    "prices_daily.parquet",
    "weights.parquet",
    "weights_evaluation.parquet",
    "holdout_long.parquet",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check() -> int:
    """Report which sample files exist, without writing anything."""
    manifest_path = SAMPLE / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    missing = [n for n in EXPECTED if not (SAMPLE / n).exists()]

    for name in EXPECTED:
        p = SAMPLE / name
        if p.exists():
            print(f"  present  {name:<28} {p.stat().st_size:>9,} B  {sha256(p)[:16]}")
        else:
            print(f"  MISSING  {name}")

    if missing:
        print(f"\n{len(missing)} file(s) missing. Run: uv run python scripts/fetch_sample.py")
        return 1
    print(f"\nAll {len(EXPECTED)} sample files present.")
    if manifest:
        print(f"Manifest source: {manifest.get('source', '(unstated)')}")
    return 0


def build() -> int:
    """Rebuild the sample from the raw M5 mirror."""
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        print("pandas is required: uv sync --group dev", file=sys.stderr)
        return 2

    if not RAW.exists():
        print(
            "Raw M5 data not found at data/raw/m5/.\n"
            "\n"
            "Download it from the ungated Nixtla mirror first (no Kaggle account needed):\n"
            "    mkdir -p data/raw/m5\n"
            "    # see data/README.md for the exact mirror URLs and file names\n"
            "\n"
            "Raw data is gitignored and must never be committed -- M5 is (c) Walmart and\n"
            "the competition rules do not grant redistribution.",
            file=sys.stderr,
        )
        return 3

    # The derivation itself lives in the pipeline module so that this script and the
    # test fixtures cannot drift apart.
    from datasets.sample import build_sample  # type: ignore[import-not-found]

    SAMPLE.mkdir(parents=True, exist_ok=True)
    written = build_sample(raw_dir=RAW, out_dir=SAMPLE, seed=SEED, n_items=N_ITEMS, n_days=N_DAYS)
    for name in sorted(written):
        p = SAMPLE / name
        print(f"  wrote  {name:<28} {p.stat().st_size:>9,} B  {sha256(p)[:16]}")
    print(f"\nRebuilt {len(written)} files with seed={SEED}, n_items={N_ITEMS}, n_days={N_DAYS}.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--check", action="store_true", help="verify presence without writing")
    args = ap.parse_args()
    raise SystemExit(check() if args.check else build())
