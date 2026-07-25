"""Rolling-origin splits. INDEX MATH ONLY -- this module never touches data.

That is precisely why it cannot leak: there is no data here to leak. A fold is a
train-end day and a list of test days, and ``max(train) < min(test)`` holds BY
CONSTRUCTION rather than by convention.

Four rolling origins at ``d_1829 / 1857 / 1885 / 1913`` (h=28) for model selection,
plus the leaderboard-comparable holdout: train ``d_1..d_1941``, test
``d_1942..d_1969`` -- the exact M5 private-leaderboard window.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from cfg.schema import WorkflowConfig


class FoldOrderError(RuntimeError):
    """A fold's test window is not strictly after its training window."""


@dataclass(frozen=True, slots=True)
class Fold:
    """One train/test split, expressed purely as day indices."""

    name: str
    train_end: int
    horizon: int
    is_holdout: bool = False

    @property
    def test_days(self) -> list[int]:
        """The horizon days, strictly after ``train_end``."""
        return list(range(self.train_end + 1, self.train_end + self.horizon + 1))

    @property
    def train_days(self) -> range:
        """``d_1 .. d_train_end``. A range, not a list: 1,941 ints is pointless to materialise."""
        return range(1, self.train_end + 1)

    def validate(self) -> None:
        """Assert the split is causal. Raises :class:`FoldOrderError` otherwise."""
        if self.horizon < 1:
            msg = f"fold {self.name}: horizon must be >= 1, got {self.horizon}"
            raise FoldOrderError(msg)
        if max(self.train_days) >= min(self.test_days):
            msg = (
                f"fold {self.name}: max(train)={max(self.train_days)} is not strictly "
                f"before min(test)={min(self.test_days)}"
            )
            raise FoldOrderError(msg)


class RollingOrigin:
    """Yields :class:`Fold` objects from a config. Stateless and cheap."""

    def __init__(
        self,
        cutoffs: list[int],
        horizon: int,
        holdout_cutoff: int | None = None,
        holdout_name: str = "holdout",
    ) -> None:
        self.cutoffs = list(cutoffs)
        self.horizon = horizon
        self.holdout_cutoff = holdout_cutoff
        self.holdout_name = holdout_name

    @classmethod
    def from_config(cls, cfg: WorkflowConfig) -> RollingOrigin:
        """Build from the ``BACKTEST`` block."""
        return cls(
            cutoffs=list(cfg.BACKTEST.ROLLING_CUTOFFS),
            horizon=cfg.BACKTEST.HORIZON,
            holdout_cutoff=cfg.BACKTEST.HOLDOUT_CUTOFF,
            holdout_name=cfg.BACKTEST.HOLDOUT_NAME,
        )

    def __iter__(self) -> Iterator[Fold]:
        """Rolling folds in ascending cutoff order, then the holdout LAST."""
        for i, cutoff in enumerate(self.cutoffs, start=1):
            fold = Fold(name=f"fold_{i}", train_end=cutoff, horizon=self.horizon)
            fold.validate()
            yield fold
        if self.holdout_cutoff is not None:
            fold = Fold(
                name=self.holdout_name,
                train_end=self.holdout_cutoff,
                horizon=self.horizon,
                is_holdout=True,
            )
            fold.validate()
            yield fold

    def folds(self) -> list[Fold]:
        """All folds as a list."""
        return list(self)

    def names(self) -> list[str]:
        """Fold directory names, for ``utils.runs.create_run``."""
        return [f.name for f in self]


def assert_no_overlap(folds: list[Fold]) -> None:
    """Assert every fold is causal and the holdout is disjoint from every rolling fold.

    The holdout must never appear as training data for a fold that is then used to
    pick a model -- that is how a holdout stops being a holdout.
    """
    for f in folds:
        f.validate()
    holdouts = [f for f in folds if f.is_holdout]
    others = [f for f in folds if not f.is_holdout]
    for h in holdouts:
        h_days = set(h.test_days)
        for o in others:
            overlap = h_days & set(o.test_days)
            if overlap:
                msg = (
                    f"holdout {h.name} test window overlaps {o.name} on "
                    f"{sorted(overlap)[:5]}... -- the holdout must be touched once, at the end"
                )
                raise FoldOrderError(msg)
