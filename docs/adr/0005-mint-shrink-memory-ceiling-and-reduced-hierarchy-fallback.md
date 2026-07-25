# MinT(shrink) on the full hierarchy: the measured memory wall

- **Status:** accepted
- **Date:** 2026-07-25

## Context

`MinTrace(mint_shrink)` needs the **full** residual covariance across series, not a
diagonal. At 42,840 series that matrix is

    42,840^2 x 8 B = 14.7 GB

before any factorisation, and the solve needs at least one more copy of comparable size.
The configured ceiling (`utils/resources.py`) is 20 GB, chosen so the machine never swaps.

## Decision

**Attempt it under the guard rather than assume.** `reconciliation/methods.py` computes
the requirement analytically first, and if it is already over the ceiling the method is
recorded as `OOM — not run` with the measured figure beside it. If it is under, the method
runs inside a `ResourceMonitor` that aborts with the named `MemoryCeilingExceededError`
the moment RSS crosses 20 GB.

Either way the outcome is a published row carrying the measurement. A row reading
`MinT(shrink) · OOM — not run · needs 14.7 GB` is a legitimate result and must not be
deleted to tidy the table.

## Measured outcome

On the 12-level M5 structure `mint_shrink` did **not** produce a score. Note the reason
is not only memory: it shares the blocker recorded in ADR 0014 — the residual sample
available to it is 28 columns wide, which cannot support a 42,840 × 42,840 covariance
estimate under any shrinkage intensity. The exact per-fold outcome and message are in
`reports/reconciliation.jsonl`.

## Consequences

- The full-hierarchy shrinkage estimate is **unmeasured**, not shown to be worse. Stated
  as such in the README limitations — those are different claims and conflating them
  would be the dishonest move.
- The reduced-hierarchy fallback (levels 1/2/3/9 = 84 series) is configured in
  `cfg/workflow_m5_full.yaml` as `RECONCILIATION.REDUCED_LEVELS` but was **not run** this
  session; see `docs/PROGRESS.md`.
- The diagonal-W MinTrace variants (`ols`, `wls_struct`, `wls_var`) have no such problem
  and all ran on the full hierarchy.
