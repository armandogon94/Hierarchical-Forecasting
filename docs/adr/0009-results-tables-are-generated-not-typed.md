# Every published number is generated; timings live in a separate file

- **Status:** accepted
- **Date:** 2026-07-25

## Context

The portfolio's prior ML repo published a fabricated **AUC-ROC of 0.964**. Prose asking
people to be careful does not prevent that. A mechanism does.

There is also a genuine tension in the acceptance criteria: results rows must carry
`fit_s` / `predict_s` / `peak_rss_gb` (AC #17), *and* two runs at the same seed on the
same commit must produce a **byte-identical** `metrics.jsonl` (AC #18). A wall-clock
measurement cannot satisfy both.

## Decision

**One source of truth, split by determinism.**

- `reports/metrics.jsonl` contains the deterministic payload only: model, reconciler, fold,
  level, `wrmsse`, `rmsse`, series counts, `weight_covered`, `coverage`, `dataset`,
  `seed`, `device`, `git_sha`. No timings, no timestamps.
- `reports/compute.jsonl` contains `fit_s`, `predict_s`, `peak_rss_gb`, `ms_per_series`,
  `utc_ts`. Inherently non-reproducible, and labelled as such.

`scripts/check_results_table.py` regenerates every table from those files into
`<!-- TABLE:name -->` marker regions and `--check` exits non-zero on any diff.

Keeping timings inside `metrics.jsonl` and calling it byte-reproducible would have made
AC #18 a lie that passed CI. Splitting the files makes both guarantees literally true.

VERIFIED: two cold runs of `make backtest` at seed 1337 produced byte-identical
`reports/metrics.jsonl` (`diff -q`, no output).

## Consequences

- A hand-typed digit cannot survive `make report` or the docs-drift workflow.
- The renderer **refuses** any row whose `dataset` is not `m5-full`, so local
  `m5-sample` and committed `synthetic` fixture numbers cannot reach a table even by
  accident (AC #16).
- A model with no measured data gets an **empty cell and a stated reason**, never an
  interpolated value.
- `peak_rss_gb` is process-wide, not model-attributable: it includes the ~5 GB scoring
  context the engine already holds. The compute table says so rather than implying the
  baseline models need 5.5 GB each.
