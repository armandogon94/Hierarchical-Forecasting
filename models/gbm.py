"""Global LightGBM with a Tweedie objective.

**Why Tweedie.** 68.0% of M5 daily observations are exactly zero (measured). The
Tweedie distribution with ``1 < p < 2`` is a compound Poisson-gamma: a point mass at
zero plus a continuous positive part. That is literally the generative story of
intermittent retail demand, whereas an L2 objective assumes a symmetric error around
a mean that is almost never realised. ``docs/adr/0006``.

**Global, not per-series.** One model over all 30,490 series. A per-series model gets
1,941 observations and no cross-series information; the global model gets 6.8 M rows
and learns that "item launched 3 weeks ago, SNAP day, price just dropped" behaves the
same way regardless of which item it is. Every top-5 M5 Accuracy solution was a global
gradient-boosted model.

**No GPU.** LightGBM ships CPU-only wheels on macOS arm64 -- there is no Metal
backend. Claiming GPU-accelerated boosting here would be factually wrong.

Every hyperparameter lives in ``cfg/hp_lightgbm.json``. There are none in this file,
and a test greps for them.
"""

from __future__ import annotations

import importlib.metadata
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from models.registry import register


class LightGBMImportError(RuntimeError):
    """``import lightgbm`` failed, almost always the macOS libomp prerequisite."""


class OpenMPConflictError(RuntimeError):
    """torch is already loaded in this process, which makes LightGBM segfault.

    MEASURED, 2026-07-25, this machine: torch 2.13.0 imported before lightgbm 4.7.0
    turns ``lgb.train`` into SIGSEGV (exit 139) with no traceback at all -- two
    ``libomp`` runtimes in one process. Detecting it here converts a silent crash
    into a message that names the cause and the fix. ``docs/adr/0012``.
    """


def _assert_no_torch_loaded() -> None:
    """Refuse to train if torch is in ``sys.modules``. One framework per process."""
    if "torch" in sys.modules:
        msg = (
            "torch is already imported in this process, and LightGBM will SIGSEGV "
            "(measured: exit 139, no traceback) because both link their own libomp.\n"
            "Run the GBM stage in its own process: a deep-learning stage must "
            "never share an interpreter with 03_train_gbm.py.\n"
            "If you called utils.seeding.set_seed(..., include_torch=True), don't."
        )
        raise OpenMPConflictError(msg)


def _import_lightgbm() -> Any:
    """Import LightGBM, converting the notorious macOS OSError into a fixable message.

    The lightgbm 4.7.0 macOS-arm64 wheel links ``@rpath/libomp.dylib`` and does not
    bundle it (verified with ``otool -L``). Without Homebrew's libomp the import dies
    with a bare OSError that says nothing about the fix. ``docs/adr/0008``.
    """
    try:
        import lightgbm
    except OSError as exc:  # pragma: no cover -- environment-specific
        msg = (
            f"import lightgbm failed: {exc}\n"
            "On macOS arm64 the LightGBM wheel links @rpath/libomp.dylib without "
            "bundling it. Fix:\n    brew install libomp\n"
            "Linux manylinux wheels have no such requirement, so CI and Docker are "
            "unaffected."
        )
        raise LightGBMImportError(msg) from exc
    return lightgbm


class _LightGBMBase:
    """Shared fit/predict plumbing for the two multi-step strategies."""

    _name = "LightGBM"
    _strategy = "direct"

    def __init__(self, hp: dict[str, Any] | None = None, seed: int = 1337) -> None:
        self.hp = dict(hp or {})
        self.seed = seed
        self._booster: Any = None
        self._ctx: Any = None
        self._columns: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """Results-table row label."""
        return self._name

    @property
    def device(self) -> str:
        """CPU by construction: no Metal backend exists for LightGBM on macOS arm64."""
        return "cpu"

    @property
    def family(self) -> str:
        """Published architecture family."""
        return "gradient boosting"

    @property
    def library(self) -> str:
        """Implementation library and exact installed version."""
        return f"lightgbm {importlib.metadata.version('lightgbm')}"

    @property
    def implementation_note(self) -> str:
        """Capacity-count convention and hardware backend."""
        return "CPU-only global booster; parameter_count is the exact number of leaf values."

    @property
    def parameter_count(self) -> int:
        """Exact number of learned leaf output values across all trees."""
        if self._booster is None:
            msg = f"{self._name}: fit() must be called before parameter_count"
            raise RuntimeError(msg)
        tree_info = self._booster.dump_model()["tree_info"]
        return sum(int(tree["num_leaves"]) for tree in tree_info)

    @property
    def resolved_params(self) -> dict[str, Any]:
        """Complete resolved LightGBM configuration."""
        return self._params()

    def bind_context(self, ctx: Any) -> None:
        """Inject the feature-building context (config, items, ids).

        The engine owns data access; a model that opened Parquet files itself would
        be able to read past its cutoff, which is exactly what the architecture
        prevents.
        """
        self._ctx = ctx

    def _params(self) -> dict[str, Any]:
        """Resolve the hyperparameter grid to a single LightGBM param dict.

        The grid is dict-of-lists (house style); with a single value per key this is
        the identity, and a real search would cross-product it here.
        """
        params = {k: (v[0] if isinstance(v, list) else v) for k, v in self.hp.items()}
        params.setdefault("objective", "tweedie")
        params["seed"] = self.seed
        params["deterministic"] = True
        params["force_row_wise"] = True
        return params

    def fit(self, y_train: NDArray[np.int32], cutoff: int) -> None:
        """Build the design matrix and train one global booster."""
        if self._ctx is None:
            msg = f"{self._name}: bind_context() must be called before fit()"
            raise RuntimeError(msg)
        _assert_no_torch_loaded()
        lgb = _import_lightgbm()
        from features.build import build_training_frame

        dm = build_training_frame(
            self._ctx.cfg,
            self._ctx.items,
            self._ctx.bottom_ids,
            y_train,
            cutoff,
            self._ctx.horizon,
            self._ctx.n_origins,
            self._ctx.origin_stride,
        )
        self._columns = dm.columns
        params = self._params()
        n_rounds = int(params.pop("num_boost_round", 300))
        cat_names = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
        cats = [c for c in cat_names if c in dm.columns]
        ds = lgb.Dataset(
            dm.x,
            label=dm.y,
            feature_name=list(dm.columns),
            categorical_feature=cats,
            free_raw_data=True,
        )
        self._booster = lgb.train(params, ds, num_boost_round=n_rounds)
        self._y_train = y_train
        self._cutoff = cutoff

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Subclass responsibility."""
        raise NotImplementedError


@register("LightGBM-Tweedie-direct")
class LightGBMDirect(_LightGBMBase):
    """Direct multi-horizon: ``horizon_step`` is a FEATURE, one model for all 28 days.

    Cheaper than 28 separate models and, unlike the recursive variant, it never feeds
    its own prediction back in -- so forecast errors cannot compound across the horizon.
    """

    _name = "LightGBM-Tweedie (direct)"
    _strategy = "direct"

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """One batched prediction over ``(n_series x horizon)`` rows."""
        from features.build import build_predict_frame

        dm = build_predict_frame(
            self._ctx.cfg,
            self._ctx.items,
            self._ctx.bottom_ids,
            self._y_train,
            self._cutoff,
            horizon,
        )
        pred = self._booster.predict(dm.x)
        return np.clip(pred.reshape(dm.n_series, horizon), 0.0, None).astype(np.float64)


@register("LightGBM-Tweedie-recursive")
class LightGBMRecursive(_LightGBMBase):
    """Recursive: predict day 1, append it to the history, re-derive features, repeat.

    Uses the same booster as the direct variant, queried 28 times with a growing
    pseudo-history. Reported even if it loses -- the direct-vs-recursive comparison is
    a deliverable, not a search for the better number.
    """

    _name = "LightGBM-Tweedie (recursive)"
    _strategy = "recursive"

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Step the horizon one day at a time, feeding predictions back into the history."""
        from features.build import build_predict_frame

        hist = self._y_train.astype(np.float32).copy()
        out = np.zeros((hist.shape[0], horizon), dtype=np.float64)
        for step in range(horizon):
            dm = build_predict_frame(
                self._ctx.cfg,
                self._ctx.items,
                self._ctx.bottom_ids,
                hist.astype(np.int32),
                self._cutoff + step,
                1,
            )
            day = np.clip(self._booster.predict(dm.x).ravel(), 0.0, None)
            out[:, step] = day
            hist = np.hstack([hist, day.astype(np.float32)[:, None]])
        return out


def main(argv: list[str] | None = None) -> int:
    """Stage 03 -- delegates to the backtest engine with the GBM models selected."""
    from backtest.engine import main as engine_main

    args = argv if argv is not None else sys.argv[1:]
    if not any(a in ("-m", "--models") for a in args):
        args = [*args, "-m", "LightGBM-Tweedie-direct,LightGBM-Tweedie-recursive"]
    return engine_main(args)
