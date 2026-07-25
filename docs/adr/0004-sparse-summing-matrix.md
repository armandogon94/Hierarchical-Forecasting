# Keep the summing matrix sparse, and fail the build if anyone densifies it

- **Status:** accepted
- **Date:** 2026-07-25

## Context

`S` maps 30,490 bottom series to all 42,840 series. Dense at float32 that is
42,840 × 30,490 × 4 B = **5.2 GB** — an allocation that would dominate the memory budget
and would be created accidentally by a single `.toarray()` or by handing `S` to a library
that densifies internally.

## Decision

`S` is a `scipy.sparse.csr_matrix` of int32, and its structure is asserted at build time
rather than trusted:

- `nnz == 12 × 30,490 == 365,880` exactly — every bottom series belongs to exactly one
  series per level, so this is a structural invariant, not an estimate
- every column sums to exactly 12
- all data values are 1
- `S.data.nbytes == 1,463,520 B` (1.4 MB), asserted under 10 MB

int32 rather than int8 because AC #5 requires the aggregation to be **exact integer
arithmetic**, asserted with `==` and not `allclose`. A float `S` would make that
unenforceable. `as_float()` is an explicit, named conversion at the linear-algebra
boundary so nobody drifts into float arithmetic silently.

`validate_s()` raises if handed a dense array, and a test passes it `S.toarray()` to prove
the check bites.

## Consequences

- The whole hierarchy costs 1.4 MB of data plus indices instead of 5.2 GB.
- `hierarchicalforecast`'s **sparse** variants (`BottomUpSparse`, `MinTraceSparse`) are
  used wherever they exist, for the same reason.
- Aggregation of the full 1,941-day panel to all 42,840 series peaks at 5.76 GB, well
  under the 20 GB ceiling.
