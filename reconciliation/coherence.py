"""Coherence assertion -- run at RUNTIME for every reconciler x model, not just in tests.

A hierarchical forecast is coherent when the aggregate rows are exactly what you get
by summing the bottom rows through ``S``. This module requires
``||S @ ytilde_bottom - ytilde_agg||_inf < 1e-6``, checked in code on every
combination, because a reconciler that quietly returns incoherent output is worse
than one that raises: the score still comes out, and it looks fine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from hierarchy.spec import HierarchySpec


class IncoherentForecastError(RuntimeError):
    """Reconciled forecasts do not satisfy ``S @ y_bottom == y_agg``."""


@dataclass(frozen=True, slots=True)
class CoherenceReport:
    """The measured coherence residual, for publication in Table 3."""

    max_abs_violation: float
    atol: float
    n_series: int
    passed: bool

    def summary(self) -> str:
        """One-line verdict."""
        return (
            f"coherence {'OK' if self.passed else 'VIOLATED'}: "
            f"||S y_b - y_a||_inf = {self.max_abs_violation:.3e} (atol {self.atol:.0e})"
        )


def coherence_residual(
    fc_all: NDArray[np.float64],
    s: sp.csr_matrix,
    spec: HierarchySpec,
) -> float:
    """``||S @ fc_bottom - fc_agg||_inf`` over the whole matrix."""
    bottom = spec.level_slice(len(spec.levels))
    rebuilt = s.astype(np.float64) @ fc_all[bottom]
    return float(np.abs(rebuilt - fc_all).max())


def check_coherent(
    fc_all: NDArray[np.float64],
    s: sp.csr_matrix,
    spec: HierarchySpec,
    atol: float = 1e-6,
) -> CoherenceReport:
    """Measure coherence without raising. Used to fill the results table."""
    v = coherence_residual(fc_all, s, spec)
    return CoherenceReport(
        max_abs_violation=v, atol=atol, n_series=fc_all.shape[0], passed=bool(v < atol)
    )


def assert_coherent(
    fc_all: NDArray[np.float64],
    s: sp.csr_matrix,
    spec: HierarchySpec,
    atol: float = 1e-6,
    label: str = "",
) -> CoherenceReport:
    """Assert coherence, raising :class:`IncoherentForecastError` on violation."""
    report = check_coherent(fc_all, s, spec, atol)
    if not report.passed:
        msg = f"{label + ': ' if label else ''}{report.summary()}"
        raise IncoherentForecastError(msg)
    return report
