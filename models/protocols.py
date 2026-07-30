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

from typing import Any, Protocol, runtime_checkable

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
class ContextBoundForecaster(Protocol):
    """A forecaster that REFUSES to fit until the engine has injected its data context.

    ``fit(y_train, cutoff)`` deliberately carries nothing but the panel and the cutoff.
    A feature-based global model needs more than that -- the calendar, the price history
    and the item dimension table -- and it must not open those files itself, because a
    model with file access can read past its own cutoff and the leakage guarantee would
    then rest on discipline instead of on structure. So the engine owns data access and
    injects it, and such a model raises rather than silently fitting on a partial context.

    That extra step is a real part of the contract, so it is declared here rather than
    discovered by ``hasattr``: :func:`backtest.engine.run` binds every model that
    satisfies this Protocol, and ``tests/models/test_protocol_conformance.py`` is
    obliged to do the same before it calls ``fit``. A model that needed a context and
    was never bound used to fail as a late ``RuntimeError`` inside the test suite; the
    Protocol makes "needs a context" a checkable property of the object instead.
    """

    def bind_context(self, ctx: Any) -> None:
        """Inject the engine-owned feature-building context. Call BEFORE ``fit``."""
        ...


@runtime_checkable
class InstrumentedForecaster(Protocol):
    """A forecaster that exposes comparable implementation and capacity metadata."""

    @property
    def parameter_count(self) -> int:
        """Exact trainable scalar count, using the model family's stated convention."""
        ...

    @property
    def family(self) -> str:
        """Architecture family used in the published comparison."""
        ...

    @property
    def library(self) -> str:
        """Implementation library and exact installed version."""
        ...

    @property
    def implementation_note(self) -> str:
        """Short distinction needed to interpret the capacity and timing numbers."""
        ...

    @property
    def resolved_params(self) -> dict[str, Any]:
        """Complete resolved model configuration logged for every training run."""
        ...


@runtime_checkable
class ReleasableForecaster(Protocol):
    """A forecaster that explicitly clears accelerator and framework state."""

    def release(self) -> None:
        """Release fitted state before another architecture is constructed."""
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
