"""The summing matrix ``S``: 42,840 x 30,490, sparse, 365,880 non-zeros.

Dense this would be 42,840 x 30,490 x 4 B = **5.2 GB**. Sparse it is 1.5 MB of data
plus indices. Every bottom series belongs to exactly one series per level, so ``nnz``
is exactly ``12 x 30,490 = 365,880`` -- a structural invariant, not an estimate, and
a test asserts it (AC #4). Densifying anywhere fails the suite.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from cfg.schema import HierarchyConfig
from hierarchy.spec import HierarchySpec, _keys_for_level

# int32, not int8: the aggregation must be EXACT integer arithmetic (AC #5) and the
# products go into a 32-bit accumulator. 365,880 x 4 B = 1.46 MB, far under the
# 10 MB budget the test enforces.
S_DTYPE = np.int32


class SummingMatrixError(RuntimeError):
    """The realised summing matrix violates a structural invariant."""


def build_s(spec: HierarchySpec, items: pl.DataFrame) -> sp.csr_matrix:
    """Build ``S`` in the canonical row order of ``spec``.

    ``S[r, c] == 1`` iff bottom series ``c`` is a member of aggregate series ``r``.
    Rows are ordered ``(level, agg1, agg2)``; columns follow ``spec.bottom_ids``.
    """
    cfg: HierarchyConfig = spec.config
    col_of = {uid: i for i, uid in enumerate(spec.bottom_ids)}
    row_of = {(s.level, s.agg1, s.agg2): r for r, s in enumerate(spec.series)}

    rows = np.empty(len(spec.levels) * spec.n_bottom, dtype=np.int32)
    cols = np.empty_like(rows)
    at = 0

    for lv in spec.levels:
        keyed = _keys_for_level(items, lv, cfg)
        for uid, a1, a2 in keyed.rows():
            rows[at] = row_of[(lv.level, a1, a2)]
            cols[at] = col_of[uid]
            at += 1

    if at != len(rows):
        msg = f"expected {len(rows)} (level, bottom) incidences, built {at}"
        raise SummingMatrixError(msg)

    s = sp.csr_matrix(
        (np.ones(at, dtype=S_DTYPE), (rows, cols)),
        shape=(spec.n_series, spec.n_bottom),
    )
    validate_s(s, spec)
    return s


def validate_s(s: sp.csr_matrix, spec: HierarchySpec) -> None:
    """Assert every structural invariant of ``S``. Called at build time, not only in tests."""
    if not sp.issparse(s):
        msg = f"S must stay sparse, got {type(s).__name__} (dense would be 5.2 GB)"
        raise SummingMatrixError(msg)
    expected_nnz = len(spec.levels) * spec.n_bottom
    if s.nnz != expected_nnz:
        msg = (
            f"nnz == {s.nnz}, expected {len(spec.levels)} x {spec.n_bottom} == {expected_nnz}. "
            "Every bottom series must belong to exactly one series per level."
        )
        raise SummingMatrixError(msg)
    if s.shape != (spec.n_series, spec.n_bottom):
        msg = f"shape {s.shape}, expected {(spec.n_series, spec.n_bottom)}"
        raise SummingMatrixError(msg)
    if not np.all(s.data == 1):
        msg = "S must be a 0/1 incidence matrix"
        raise SummingMatrixError(msg)
    # Each column must have exactly one 1 per level -> exactly n_levels ones.
    per_col = np.asarray(s.sum(axis=0)).ravel()
    if not np.all(per_col == len(spec.levels)):
        bad = int(np.argmin(per_col == len(spec.levels)))
        msg = (
            f"column {bad} ({spec.bottom_ids[bad]}) appears in {per_col[bad]} "
            f"series, expected {len(spec.levels)}"
        )
        raise SummingMatrixError(msg)


def bottom_block(s: sp.csr_matrix, spec: HierarchySpec) -> sp.csr_matrix:
    """The bottom-level rows of ``S`` -- an identity block when the ordering is right."""
    return s[spec.level_slice(len(spec.levels))]


def as_float(s: sp.csr_matrix) -> sp.csr_matrix:
    """A float64 view for the linear-algebra boundary (``hierarchicalforecast``).

    Kept explicit so nobody accidentally does float arithmetic where AC #5 demands
    exact integers.
    """
    return s.astype(np.float64)
