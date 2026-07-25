"""The one interface that lets a single table rank Croston against N-HiTS.

Every forecaster -- a five-line seasonal naive, a global LightGBM, a torch model --
implements the same three members. The backtest engine is written once against this
Protocol and never learns which concrete class it is holding. That uniform duck-typed
interface across heterogeneous libraries is the highest-leverage abstraction in the
house style (REFERENCE-STYLE-GUIDE §1.1 #7).

``models/`` never imports from ``reconciliation/`` or ``metrics/`` -- the engine
composes them (layout invariant).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class Forecaster(Protocol):
    """A bottom-level point forecaster.

    Forecasts are produced at the BOTTOM level only (30,490 series) and aggregated
    through ``S``. A global bottom-level model aggregated that way is already coherent,
    which is exactly why reconciliation is expected to be a no-op or a small loss --
    the finding this repo is set up to measure honestly.
    """

    @property
    def name(self) -> str:
        """Stable identifier used as the results-table row label."""
        ...

    @property
    def device(self) -> str:
        """``'cpu'`` or ``'mps'``. Published numbers are always CPU (ADR 0007)."""
        ...

    def fit(self, y_train: NDArray[np.int32], cutoff: int) -> None:
        """Fit on ``(n_bottom, cutoff)`` bottom-level actuals over ``d_1..d_cutoff``.

        ``cutoff`` is passed explicitly so a model can build calendar features without
        ever inferring "now" from the data's shape.
        """
        ...

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Return ``(n_bottom, horizon)`` point forecasts for the days after the cutoff."""
        ...


@runtime_checkable
class Reconciler(Protocol):
    """Maps incoherent base forecasts to coherent ones. Same shape as a model."""

    @property
    def name(self) -> str:
        """Stable identifier used as the results-table row label."""
        ...

    def reconcile(
        self,
        base_all: NDArray[np.float64],
        residuals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """``(n_series, h)`` base forecasts -> ``(n_series, h)`` coherent forecasts.

        ``residuals`` is ``(n_series, n_hist)`` in-sample errors, required by
        ``MinTrace(wls_var)`` and ``MinTrace(mint_shrink)`` and ignored by the rest.
        """
        ...
