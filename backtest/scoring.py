"""Everything a fold needs to be scored: ``S``, weights, scales, actuals.

Assembled once per fold and reused across every model and reconciler, because the
scale denominator over 42,840 series x 1,941 days is the second most expensive
computation in the pipeline and it depends only on the cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from cfg.schema import WorkflowConfig
from datasets.folds import Fold
from hierarchy.aggregate import actuals_panel, aggregate, train_panel
from hierarchy.spec import HierarchySpec
from hierarchy.weights import CutoffWeightVector, weight_window_for_cutoff
from metrics.scaling import scale_denominator, usable_mask
from metrics.wrmsse import WrmsseResult, wrmsse

# Row-chunk size for the scale computation. 5,000 x 1,941 float64 == 78 MB per
# working array, so the whole stage stays around 1 GB instead of spiking to 1.5 GB
# for a single vectorised call. Chunking costs nothing measurable here.
_SCALE_CHUNK = 5_000


class WeightWindowMismatchError(RuntimeError):
    """A fold is being scored with weights derived from a different origin."""


def assert_weight_window_matches_fold(
    cfg: WorkflowConfig,
    fold: Fold,
    weights: NDArray[np.float64],
) -> tuple[int, int]:
    """Crash unless weights use the configured trailing window at this fold's origin."""
    if not isinstance(weights, CutoffWeightVector):
        msg = (
            f"{fold.name}: weights have no recorded dollar-sales window; "
            "use weights_for_cutoff() rather than an untagged or loaded array"
        )
        raise WeightWindowMismatchError(msg)
    weight_window = weights.weight_window
    expected = weight_window_for_cutoff(cfg, fold.train_end)
    if weight_window != expected:
        msg = (
            f"{fold.name}: weight window d_{weight_window[0]}..d_{weight_window[1]} "
            f"does not match required fold-local window d_{expected[0]}..d_{expected[1]} "
            f"ending at train_end={fold.train_end}"
        )
        raise WeightWindowMismatchError(msg)
    return weight_window


@dataclass(frozen=True, slots=True)
class ScoringContext:
    """Immutable per-fold scoring inputs, all in canonical row order."""

    fold: Fold
    spec: HierarchySpec
    s: sp.csr_matrix
    weights: NDArray[np.float64]
    weight_window: tuple[int, int]
    scale: NDArray[np.float64]
    level_of_row: NDArray[np.int_]
    y_true_all: NDArray[np.int32]
    y_train_bottom: NDArray[np.int32]

    @property
    def n_usable(self) -> int:
        """Series with a finite, positive scale -- the ones that can be scored at all."""
        return int(usable_mask(self.scale).sum())

    def score(self, yhat_all: NDArray[np.float64]) -> WrmsseResult:
        """WRMSSE of an aggregate-level forecast matrix against this fold's actuals."""
        return wrmsse(
            self.y_true_all,
            yhat_all,
            self.scale,
            self.weights,
            self.level_of_row,
        )


def aggregate_scale(
    s: sp.csr_matrix,
    y_bottom: NDArray[np.int32],
    *,
    chunk: int = _SCALE_CHUNK,
) -> NDArray[np.float64]:
    """RMSSE scale denominators for all ``S.shape[0]`` series, computed in row chunks.

    The aggregation is done per chunk so the full 42,840 x n_days float64 panel never
    exists. Values are TRAIN-ONLY and masked to each series' post-launch window --
    see ``metrics/scaling.py`` for why that mask is the load-bearing detail.
    """
    n_rows = s.shape[0]
    out = np.empty(n_rows, dtype=np.float64)
    for lo in range(0, n_rows, chunk):
        hi = min(lo + chunk, n_rows)
        block = aggregate(s[lo:hi], y_bottom)
        out[lo:hi] = scale_denominator(block, mask_leading_zeros=True)
    return out


def build_context(
    cfg: WorkflowConfig,
    spec: HierarchySpec,
    s: sp.csr_matrix,
    weights: NDArray[np.float64],
    fold: Fold,
) -> ScoringContext:
    """Materialise a fold's scoring context.

    Reads the training panel up to ``fold.train_end`` and the actuals for
    ``fold.test_days`` -- and nothing else. The holdout actuals live in a different
    Parquet file, so a fold whose test window is inside the training range cannot
    accidentally pull them in.
    """
    weight_window = assert_weight_window_matches_fold(cfg, fold, weights)
    y_train = train_panel(cfg, spec, fold.train_end)
    scale = aggregate_scale(s, y_train)
    test = fold.test_days
    y_true_bottom = actuals_panel(cfg, spec, test[0], test[-1])
    y_true_all = aggregate(s, y_true_bottom)
    return ScoringContext(
        fold=fold,
        spec=spec,
        s=s,
        weights=weights,
        weight_window=weight_window,
        scale=scale,
        level_of_row=np.asarray(spec.level_of_row()),
        y_true_all=y_true_all,
        y_train_bottom=y_train,
    )
