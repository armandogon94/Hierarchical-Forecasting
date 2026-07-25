# Rolling-origin backtesting plus one leaderboard-comparable holdout

- **Status:** accepted
- **Date:** 2026-07-25

## Context

A random train/test split on a time series is meaningless — it lets the model interpolate
between observed days. A single holdout is honest but gives no spread, and on 28-day M5
windows the fold-to-fold variation is large enough that a single number misleads.

## Decision

Four rolling origins at `d_1829 / 1857 / 1885 / 1913`, horizon 28, for all model
selection; **plus** one final holdout training on `d_1..d_1941` and testing
`d_1942…d_1969` — the exact M5 private-leaderboard window.

`datasets/folds.py` contains **index math only**. It imports no data library at all, and
a test greps the file to keep it that way. That is *why* it cannot leak: there is no data
in it to leak.

`assert_no_overlap()` refuses to run if any holdout test day appears in a rolling fold's
test window. It has already earned its keep — it caught a real bug in the sample config
where the last rolling cutoff equalled the holdout cutoff, so fold 4 and the holdout were
scoring the same 28 days.

## Consequences

- Every headline number is reported as `holdout` **and** `4-fold mean ± std`.
- The holdout is touched once, at the end. No reconciler, hyperparameter or feature window
  was chosen using it.
- Because the holdout is the M5 private-LB window, our score is directly comparable to the
  public leaderboard. It is **not** an out-of-time result relative to the literature —
  the M5 community has collectively seen this window. Stated in the README limitations.
- Holdout actuals live in a physically separate Parquet file (`holdout_long.parquet`) that
  only the evaluator opens, so a feature builder cannot reach them by accident.
