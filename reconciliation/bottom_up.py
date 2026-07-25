"""Bottom-up reconciliation, written from scratch, as the PARITY ORACLE.

Thirty lines that exist so the library can be checked against something. If our
implementation and ``hierarchicalforecast.BottomUp`` agree to 1e-9 on the full
42,840-series hierarchy, then our ``S``, our row ordering and our bottom-block
identification are all consistent with the library's -- which is a far stronger
statement than "the library ran without raising" (AC #10).

Bottom-up is the trivial reconciler: discard every aggregate forecast and re-derive
it by summing the bottom level. Note what that implies for this project -- a GLOBAL
bottom-level model aggregated through ``S`` is ALREADY bottom-up coherent, so
BottomUp should be an exact no-op on our base forecasts. Measuring that no-op is a
result, not a wasted run.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from hierarchy.spec import HierarchySpec


class BottomUpReference:
    """Reference bottom-up reconciler. No library calls, no cleverness."""

    def __init__(self, s: sp.csr_matrix, spec: HierarchySpec) -> None:
        self.s = s.astype(np.float64)
        self.spec = spec
        self.bottom = spec.level_slice(len(spec.levels))

    @property
    def name(self) -> str:
        """Results-table row label."""
        return "BottomUp(own)"

    def reconcile(
        self,
        base_all: NDArray[np.float64],
        residuals: NDArray[np.float64] | None = None,  # noqa: ARG002 -- Protocol shape
    ) -> NDArray[np.float64]:
        """Take the bottom rows and re-sum every aggregate from them.

        ``ytilde = S @ yhat_bottom``. That is the entire method.
        """
        yhat_bottom = base_all[self.bottom]
        out: NDArray[np.float64] = self.s @ yhat_bottom
        return out
