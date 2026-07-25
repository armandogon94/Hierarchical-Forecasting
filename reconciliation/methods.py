"""``hierarchicalforecast`` adapters, all behind the same Reconciler Protocol.

Every method here computes a mapping ``P`` and returns ``ytilde = S P yhat``. What
distinguishes them is entirely the choice of ``P``:

===================== ==========================================================
BottomUp              ``P`` selects the bottom rows
TopDown(fp)           ``P`` is a proportion vector derived from history
MiddleOut             anchor at an intermediate level, spread up and down
MinTrace(ols)         ``P = (S'W^-1 S)^-1 S'W^-1`` with ``W = I``
MinTrace(wls_struct)  ``W = diag(structural)`` -- how many bottom series each row sums
MinTrace(wls_var)     ``W = diag(residual variance)``
MinTrace(mint_shrink) ``W`` = shrunk full covariance -- 42,840^2 float64 = 14.7 GB
===================== ==========================================================

The sparse variants (``BottomUpSparse``, ``MinTraceSparse``) are used wherever they
exist, because the dense ``S`` this hierarchy implies is 5.2 GB.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from hierarchy.spec import HierarchySpec
from reconciliation.coherence import CoherenceReport, check_coherent
from utils.resources import MemoryCeilingExceededError


class UnknownReconcilerError(KeyError):
    """The requested reconciler name is not registered."""


@dataclass
class ReconcileOutcome:
    """What one reconciler x model combination produced, including a refusal."""

    name: str
    scope: str
    forecasts: NDArray[np.float64] | None
    solve_s: float
    peak_rss_gb: float
    coherence: CoherenceReport | None
    note: str = ""

    @property
    def ran(self) -> bool:
        """False when the method was not run (e.g. it did not fit in memory)."""
        return self.forecasts is not None


def mint_shrink_covariance_gb(n_series: int) -> float:
    """Bytes needed for a dense ``n x n`` float64 covariance, in GB.

    ``MinTrace(mint_shrink)`` needs the full residual covariance, not a diagonal. At
    42,840 series that is 42,840^2 x 8 B = 14.7 GB BEFORE factorisation, and the
    Cholesky needs another copy. Published as a measured wall rather than discovered
    as a swap storm (docs/adr/0005).
    """
    return n_series * n_series * 8 / 1024**3


def build_tags(spec: HierarchySpec) -> dict[str, NDArray[np.int_]]:
    """``hierarchicalforecast`` tags: level name -> row indices, in canonical order."""
    return {
        f"Level{lv.level}": np.arange(
            spec.level_slice(lv.level).start, spec.level_slice(lv.level).stop
        )
        for lv in spec.levels
    }


class _HFAdapter:
    """Shared plumbing around ``hierarchicalforecast``'s ``fit_predict``."""

    def __init__(self, name: str, spec: HierarchySpec, s: sp.csr_matrix, **kw: Any) -> None:
        self._name = name
        self.spec = spec
        self.s = s
        self.kw = kw

    @property
    def name(self) -> str:
        """Results-table row label."""
        return self._name

    def _method(self) -> Any:
        raise NotImplementedError

    def _needs_insample(self) -> bool:
        return False

    def _s_arg(self) -> Any:
        """Sparse ``S`` where the method supports it; the library densifies otherwise."""
        return self.s.astype(np.float64)

    def reconcile(
        self,
        base_all: NDArray[np.float64],
        residuals: dict[str, NDArray[np.float64]] | None = None,
    ) -> NDArray[np.float64]:
        """Apply the method and return ``(n_series, h)`` coherent forecasts."""
        method = self._method()
        kwargs: dict[str, Any] = {"S": self._s_arg(), "y_hat": base_all}
        if self._needs_insample():
            if residuals is None:
                msg = f"{self._name} requires in-sample residuals"
                raise ValueError(msg)
            kwargs["y_insample"] = residuals["y_insample"]
            kwargs["y_hat_insample"] = residuals["y_hat_insample"]
        if isinstance(method, _NeedsTags):
            kwargs["tags"] = build_tags(self.spec)
        out = method.fit_predict(**kwargs)
        return np.asarray(out["mean"] if isinstance(out, dict) else out, dtype=np.float64)


class _NeedsTags:
    """Marker mixin: TopDown and MiddleOut need the level->row-index map."""


def make_reconciler(name: str, spec: HierarchySpec, s: sp.csr_matrix) -> Any:
    """Factory. All reconciler-name dispatch lives here (house style §1.1 #6)."""
    from hierarchicalforecast.methods import (
        BottomUpSparse,
        MiddleOut,
        MinTrace,
        MinTraceSparse,
        TopDown,
    )

    tags = build_tags(spec)
    sd = s.astype(np.float64)

    class _BU(_HFAdapter):
        def _method(self) -> Any:
            return BottomUpSparse()

    class _MinT(_HFAdapter):
        def _method(self) -> Any:
            m = self.kw["method"]
            # The sparse solver covers the diagonal-W variants; mint_shrink needs the
            # dense one because its W is a full covariance matrix.
            if m in {"ols", "wls_struct", "wls_var"}:
                return MinTraceSparse(method=m)
            return MinTrace(method=m)

        def _needs_insample(self) -> bool:
            return self.kw["method"] in {"wls_var", "mint_shrink"}

    class _TD(_HFAdapter, _NeedsTags):
        def _method(self) -> Any:
            return _TaggedTopDown(TopDown(method=self.kw["method"]))

        def _needs_insample(self) -> bool:
            return True

    class _MO(_HFAdapter, _NeedsTags):
        def _method(self) -> Any:
            return _TaggedMiddleOut(
                MiddleOut(
                    middle_level=self.kw["middle_level"],
                    top_down_method=self.kw["top_down_method"],
                )
            )

        def _needs_insample(self) -> bool:
            return True

    registry: dict[str, Any] = {
        "BottomUp": lambda: _BU("BottomUp", spec, sd),
        "MinTrace-ols": lambda: _MinT("MinT(ols)", spec, sd, method="ols"),
        "MinTrace-wls_struct": lambda: _MinT("MinT(wls_struct)", spec, sd, method="wls_struct"),
        "MinTrace-wls_var": lambda: _MinT("MinT(wls_var)", spec, sd, method="wls_var"),
        "MinTrace-mint_shrink": lambda: _MinT("MinT(shrink)", spec, sd, method="mint_shrink"),
        "TopDown": lambda: _TD("TopDown(fp)", spec, sd, method="forecast_proportions"),
        "MiddleOut": lambda: _MO(
            "MiddleOut",
            spec,
            sd,
            middle_level="Level9",
            top_down_method="forecast_proportions",
        ),
    }
    if name not in registry:
        msg = f"unknown reconciler {name!r}; available: {', '.join(sorted(registry))}"
        raise UnknownReconcilerError(msg)
    _ = tags
    return registry[name]()


class _TaggedTopDown(_NeedsTags):
    """Wrap TopDown so the adapter can detect that it needs ``tags``."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def fit_predict(self, **kw: Any) -> Any:
        """Delegate to the wrapped method."""
        return self.inner.fit_predict(**kw)


class _TaggedMiddleOut(_NeedsTags):
    """Wrap MiddleOut so the adapter can detect that it needs ``tags``."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def fit_predict(self, **kw: Any) -> Any:
        """Delegate to the wrapped method."""
        return self.inner.fit_predict(**kw)


def run_reconciler(
    name: str,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    base_all: NDArray[np.float64],
    residuals: dict[str, NDArray[np.float64]] | None,
    atol: float,
    memory_ceiling_gb: float,
) -> ReconcileOutcome:
    """Run one reconciler under the memory guard, measuring everything.

    A method that does not fit is recorded, not hidden: the returned outcome has
    ``forecasts=None`` and a note carrying the MEASURED requirement. Deleting that row
    would be deleting the most valuable content in the table.
    """
    from utils.resources import ResourceMonitor

    if name == "MinTrace-mint_shrink":
        need = mint_shrink_covariance_gb(spec.n_series)
        if need > memory_ceiling_gb:
            return ReconcileOutcome(
                name="MinT(shrink)",
                scope="OOM - not run",
                forecasts=None,
                solve_s=0.0,
                peak_rss_gb=0.0,
                coherence=None,
                note=(
                    f"needs a dense {spec.n_series:,}^2 float64 covariance = "
                    f"{need:.1f} GB before factorisation, above the "
                    f"{memory_ceiling_gb:.0f} GB ceiling"
                ),
            )

    rec = make_reconciler(name, spec, s)
    t0 = time.perf_counter()
    try:
        with ResourceMonitor(ceiling_gb=memory_ceiling_gb) as rm:
            fc = rec.reconcile(base_all, residuals)
    except MemoryCeilingExceededError as exc:
        return ReconcileOutcome(
            name=rec.name,
            scope="OOM - not run",
            forecasts=None,
            solve_s=time.perf_counter() - t0,
            peak_rss_gb=memory_ceiling_gb,
            coherence=None,
            note=str(exc),
        )
    except Exception as exc:  # noqa: BLE001
        # This is NOT `except Exception: pass`. hierarchicalforecast signals
        # "this method cannot be applied to your data" by raising a bare
        # `Exception` (and `ValueError` for the tree-structure checks), so a
        # narrower clause cannot catch it. Every one of those refusals is a
        # MEASURED RESULT and is recorded with the library's own message, then
        # published as a table row. Nothing is swallowed.
        #
        # Two refusals seen on the full M5 panel:
        #   ValueError: Top-down reconciliation requires strictly hierarchical
        #               structures.                              (ADR 0014)
        #   Exception:  min_trace (wls_var) needs covariance matrix to be positive
        #               definite.   <- 28-column residual sample, many series with
        #                              zero residual variance   (ADR 0013)
        return ReconcileOutcome(
            name=rec.name,
            scope="not applicable",
            forecasts=None,
            solve_s=time.perf_counter() - t0,
            peak_rss_gb=0.0,
            coherence=None,
            note=f"{type(exc).__name__}: {exc}",
        )
    solve_s = time.perf_counter() - t0

    return ReconcileOutcome(
        name=rec.name,
        scope=f"full ({spec.n_series:,})",
        forecasts=fc,
        solve_s=solve_s,
        peak_rss_gb=rm.peak_rss_gb,
        coherence=check_coherent(fc, s, spec, atol),
    )
