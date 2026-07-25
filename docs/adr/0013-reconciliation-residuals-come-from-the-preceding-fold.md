# Estimate reconciliation residuals from the preceding fold, not from a refit

- **Status:** accepted
- **Date:** 2026-07-25

## Context

`MinTrace(wls_var)` and `MinTrace(mint_shrink)` need in-sample residuals. Three options
were available:

1. Refit each base model on a shorter window to generate fitted values — doubles the cost
   of every model and changes what "the model" means.
2. Use the model's fitted values on the training window — most of our models
   (SeasonalNaive, Croston via `statsforecast.forecast`) do not expose them.
3. Use a strictly earlier, strictly disjoint out-of-sample window.

## Decision

Option 3. For fold *F*, the residual sample is the **immediately preceding fold's** 28-day
out-of-sample errors. For the holdout (train ≤ `d_1941`) that is fold 4's errors over
`d_1914…d_1941`.

This is leak-free by construction: the residual window is entirely before the window being
scored, and it is a genuine out-of-sample error distribution rather than an optimistic
in-sample one.

Consequence of the choice, stated rather than hidden: **fold 1 has no preceding fold**, so
variance-based methods have no residual source there and their rows read
`no residual source`. They start at fold 2.

## Consequences

- No reconciler ever sees the window it is about to be scored on.
- The residual sample is **28 columns wide**. That is thin for a diagonal variance
  estimate and hopeless for a 42,840 × 42,840 covariance — see ADR 0005. The narrowness
  is a real limitation of this design and is listed in the README.
- Widening it (e.g. concatenating several preceding folds) is the obvious next improvement
  and is recorded in `docs/PROGRESS.md` as future work.
