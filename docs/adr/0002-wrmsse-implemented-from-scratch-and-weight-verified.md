# Implement WRMSSE from scratch and prove it against Walmart's published weights

- **Status:** accepted
- **Date:** 2026-07-25

## Context

WRMSSE is easy to implement plausibly and wrongly. It has at least four independent
places to go wrong: the per-level weights, the series ordering, the scale denominator's
launch mask, and which of the two published weights files you use. Every one of those
errors produces a number that *looks* like a WRMSSE.

A wrong metric silently invalidates every other number in the repo. Using a library
implementation would remove the error but also remove the evidence — and this repo exists
partly to demonstrate metric rigour.

## Decision

Implement the metric from scratch (`metrics/scaling.py`, `metrics/wrmsse.py`) and treat
**weight parity as a blocking gate**: recompute all 42,840 official dollar-sales weights
from `sales × sell_price` and assert agreement with Walmart's `weights_evaluation.csv`
to `1e-6` before any model is allowed to run.

MEASURED, 2026-07-25, full panel:

- `max |our weight − official| = 5.000e-13` over **all 42,840 rows**, joined on
  `(Level_id, Agg_Level_1, Agg_Level_2)` — never positionally.
- `max |our Dollar_Sales − official| = 7.78e-08`
- every one of the 12 levels sums to `1.000000000`
- the window is `d_1914…d_1941` (the last 28 **training** days), total `3,900,976.02`

Two findings the gate produced, both of which would otherwise have been silent:

1. **Level 11 is keyed `(state_id, item_id)` — state first** — in the official file, the
   reverse of what "Item × State" suggests. The wrong order misaligns 9,147 series while
   still yielding a plausible score. It is now declared as data in `cfg/hierarchy_m5.yaml`.
2. `sell_price` must be `DOUBLE`. At float32 the dollar totals drift by up to 1.7e-02,
   which reads like a real disagreement but is pure representation error.

## Consequences

- Because weights sum to exactly 1.0 within each level, WRMSSE is the **unweighted mean
  of 12 per-level weighted RMSSE scores**. That identity is asserted, not assumed.
- `tests/hierarchy/test_weights.py` includes **negative controls**: using
  `weights_validation.csv` fails parity, and so does the `d_1886…d_1913` window. A parity
  test that can only ever pass proves nothing.
- The metric is comparable to the public M5 leaderboard, which is what makes the external
  citation in `reports/RESULTS.md` meaningful rather than decorative.
