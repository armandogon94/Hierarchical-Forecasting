# The M5 12-level structure is a GROUPED hierarchy, which rules out TopDown and MiddleOut

- **Status:** accepted
- **Date:** 2026-07-25

## Context

The brief asks for six reconcilers including `TopDown(forecast_proportions)` and
`MiddleOut`. Both were implemented and both were **refused by the library**:

    ValueError: Top-down reconciliation requires strictly hierarchical structures.
    ValueError: Middle out reconciliation requires strictly hierarchical structures.

This is not a bug in the adapter. It is a structural fact about M5 that most write-ups
gloss over.

## Context — why it is refused

A *strictly hierarchical* (tree) structure gives every node exactly one parent. The M5
12-level structure does not:

- **Level 10 (Item, 3,049)** aggregates one item across *all 10 stores*, cutting straight
  across Level 3 (Store).
- **Level 6 (State × Category)** is not nested under Level 3 (Store) — the two partitions
  cross.
- A Level-12 series therefore has many ancestors at the same "depth", not one.

M5 is a **grouped** (cross-sectional) hierarchy: multiple overlapping partitions of the
same bottom level. Top-down and middle-out are only *defined* on trees, because both
require a unique parent whose forecast can be disaggregated by proportions. There is no
correct answer for them to compute here.

## Decision

Do not force them. Catch the `ValueError`, record the method with
`scope = "not applicable"` and the library's **exact message** as the note, and publish
the row.

## Consequences

- Table 3 has two rows that are refusals with reasons, not blanks and not silent omissions.
- Only the bottom-up and MinTrace families are applicable to M5, which is precisely why
  every top M5 solution forecasts at the bottom level and aggregates upward.
- This *strengthens* the repo's central finding rather than weakening it: 4 of the 7
  reconcilers attempted are either mathematically inapplicable or a measured no-op on this
  structure, and the reason in each case is a property of the hierarchy rather than of the
  implementation.
