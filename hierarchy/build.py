"""Stage 01 -- build ``S``, recompute the weights, and PROVE they are the official ones.

This is the blocking gate for the whole project. Nothing downstream is meaningful
until ``WEIGHT PARITY: PASS`` prints here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from cfg.schema import load_workflow
from datasets.panel import assert_key_parity
from hierarchy.aggregate import aggregate, load_items, train_panel
from hierarchy.spec import HierarchySpec, build_spec
from hierarchy.summing_matrix import build_s
from hierarchy.weights import (
    WeightParityReport,
    assert_parity,
    cache_weights_for_cutoff,
    compute_weights,
    dollar_sales_bottom,
    save_weights,
    verify_against_official,
)
from utils.logging import configure_logging, get_logger
from utils.resources import ResourceMonitor

log = get_logger(__name__)


def build_all(config_path: str) -> tuple[HierarchySpec, sp.csr_matrix, WeightParityReport]:
    """Resolve the spec, build ``S``, compute and verify weights. Raises on any failure."""
    cfg = load_workflow(config_path)
    n_keys = assert_key_parity(cfg)
    log.info("hierarchy.key_parity", n_bottom=n_keys)

    items = load_items(cfg)
    spec = build_spec(items, cfg.HIERARCHY.SPEC_FILE)
    log.info("hierarchy.spec", n_series=spec.n_series, cardinalities=list(spec.cardinalities))

    s = build_s(spec, items)
    log.info("hierarchy.summing_matrix", shape=s.shape, nnz=s.nnz, data_bytes=s.data.nbytes)

    cutoff = cfg.DATA.N_TRAIN_DAYS
    window = cfg.HIERARCHY.WEIGHT_WINDOW_DAYS
    ds_bottom = dollar_sales_bottom(cfg, spec, cutoff, window)
    ds_all, weights = compute_weights(s, ds_bottom, spec)
    report = verify_against_official(cfg, spec, weights, ds_all, (cutoff - window + 1, cutoff))
    assert_parity(report)

    save_weights(Path(cfg.DATA.PROCESSED_DIR) / "weights.parquet", spec, weights)
    cache_weights_for_cutoff(cfg, cutoff, weights)
    sp.save_npz(Path(cfg.DATA.PROCESSED_DIR) / "summing_matrix.npz", s.tocoo())
    return spec, s, report


def main(argv: list[str] | None = None) -> int:
    """Stage 01 entrypoint. Prints the 12-level table and the parity verdict."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="cfg/workflow_m5_full.yaml")
    ap.add_argument(
        "--verify-aggregation",
        action="store_true",
        help="also prove S reproduces every non-bottom series exactly (AC #5); ~30 s, 600 MB",
    )
    args = ap.parse_args(argv)

    configure_logging()
    cfg = load_workflow(args.config)

    with ResourceMonitor() as rm:
        spec, s, report = build_all(args.config)

        agg_ok: bool | None = None
        if args.verify_aggregation:
            y_bottom = train_panel(cfg, spec, cfg.DATA.N_TRAIN_DAYS)
            y_all = aggregate(s, y_bottom)
            bottom = spec.level_slice(len(spec.levels))
            agg_ok = bool(np.array_equal(y_all[bottom], y_bottom))
            total = y_all[spec.level_slice(1)][0]
            log.info(
                "hierarchy.aggregation_check",
                bottom_roundtrip_exact=agg_ok,
                level1_total_units=int(total.sum()),
            )

    print("\n== 01_build_hierarchy ==")
    print(f"  {'Lvl':>3}  {'Grouping':<20} {'# series':>9}  {'Sum weights':>12}")
    for lv in spec.levels:
        print(
            f"  {lv.level:>3}  {lv.name:<20} {spec.cardinalities[lv.level - 1]:>9,}"
            f"  {report.level_sums[lv.level]:>12.9f}"
        )
    print(f"  {'':>3}  {'TOTAL':<20} {spec.n_series:>9,}")
    print()
    print(f"  S: {s.shape[0]:,} x {s.shape[1]:,} sparse, nnz={s.nnz:,}, data={s.data.nbytes:,} B")
    print(f"  dollar-sales window: d_{report.window[0]}..d_{report.window[1]}")
    print(f"  max |our Dollar_Sales - official| = {report.max_abs_diff_dollars:.4e}")
    print(f"  {report.summary()}")
    if agg_ok is not None:
        print(f"  AGGREGATION ROUND-TRIP EXACT: {agg_ok}")
    print(f"  wall_s      = {rm.wall_s:.1f}")
    print(f"  peak_rss_gb = {rm.peak_rss_gb:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
