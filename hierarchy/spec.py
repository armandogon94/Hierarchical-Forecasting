"""The 12-level M5 hierarchy, resolved from ``cfg/hierarchy_m5.yaml``.

Levels are DATA, not code: adding a level is a YAML edit. This module turns the
declaration into a canonical, deterministic series index.

The canonical order is ``(level asc, Agg_Level_1 asc, Agg_Level_2 asc)``. Every
artifact in the repo -- the summing matrix rows, the weight vector, the aggregated
panel, the forecast matrices -- is in that order, so nothing is ever aligned by
accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from cfg.schema import HierarchyConfig, LevelSpecModel, load_hierarchy_config

# The verified cardinalities. A test asserts each one INDIVIDUALLY (AC #2) --
# the total 42,840 can be right while two levels are swapped.
EXPECTED_CARDINALITIES: tuple[int, ...] = (1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490)
N_SERIES_TOTAL = 42_840


class CardinalityError(RuntimeError):
    """A level produced a different number of series than the spec declares."""


@dataclass(frozen=True, slots=True)
class SeriesKey:
    """One of the 42,840 series, keyed exactly as ``weights_evaluation.csv`` keys it."""

    level: int
    agg1: str
    agg2: str

    @property
    def level_id(self) -> str:
        """The official ``Level_id`` string, e.g. ``'Level12'``."""
        return f"Level{self.level}"


@dataclass(frozen=True, slots=True)
class HierarchySpec:
    """Resolved hierarchy: the level declarations plus the canonical series index."""

    config: HierarchyConfig
    levels: tuple[LevelSpecModel, ...]
    series: tuple[SeriesKey, ...]
    bottom_ids: tuple[str, ...]

    @property
    def n_series(self) -> int:
        """Total series across all levels (42,840 for M5)."""
        return len(self.series)

    @property
    def n_bottom(self) -> int:
        """Number of bottom-level series (30,490 for M5)."""
        return len(self.bottom_ids)

    @property
    def cardinalities(self) -> tuple[int, ...]:
        """Series count per level, in level order."""
        counts = [0] * len(self.levels)
        for s in self.series:
            counts[s.level - 1] += 1
        return tuple(counts)

    def level_slice(self, level: int) -> slice:
        """Row range of ``level`` in the canonical order. Contiguous by construction."""
        start = sum(self.cardinalities[: level - 1])
        return slice(start, start + self.cardinalities[level - 1])

    def level_of_row(self) -> list[int]:
        """Level number for each of the ``n_series`` rows."""
        return [s.level for s in self.series]


def _keys_for_level(items: pl.DataFrame, lv: LevelSpecModel, cfg: HierarchyConfig) -> pl.DataFrame:
    """Map every bottom series to its ``(agg1, agg2)`` key at ``lv``.

    The ORDER of ``lv.keys`` decides which key becomes Agg_Level_1. Level 11 is
    ``(state_id, item_id)`` -- state first -- which matches the official file and
    is the reverse of what "Item x State" suggests. That is why the order is
    declared as data rather than inferred from the level's name.
    """
    if len(lv.keys) == 0:
        return items.select(
            pl.col("unique_id"),
            pl.lit(cfg.total_label).alias("agg1"),
            pl.lit(cfg.unused_label).alias("agg2"),
        )
    if len(lv.keys) == 1:
        return items.select(
            pl.col("unique_id"),
            pl.col(lv.keys[0]).alias("agg1"),
            pl.lit(cfg.unused_label).alias("agg2"),
        )
    return items.select(
        pl.col("unique_id"),
        pl.col(lv.keys[0]).alias("agg1"),
        pl.col(lv.keys[1]).alias("agg2"),
    )


def build_spec(items: pl.DataFrame, spec_file: str | Path) -> HierarchySpec:
    """Resolve the hierarchy against a concrete 30,490-row items table.

    ``items`` must carry ``unique_id`` plus every column named in any level's ``keys``.
    Raises :class:`CardinalityError` when a level's realised size disagrees with the
    declared ``n_series`` -- catching a mis-declared key column at load time rather
    than as a silent misalignment at scoring time.
    """
    cfg = load_hierarchy_config(spec_file)
    bottom_ids = tuple(sorted(items.get_column("unique_id").to_list()))

    series: list[SeriesKey] = []
    for lv in cfg.levels:
        keyed = _keys_for_level(items, lv, cfg)
        distinct = (
            keyed.select("agg1", "agg2").unique().sort(["agg1", "agg2"]).rows()  # deterministic
        )
        if len(distinct) != lv.n_series:
            msg = (
                f"level {lv.level} ({lv.name}) produced {len(distinct)} series from "
                f"keys={lv.keys}, spec declares {lv.n_series}"
            )
            raise CardinalityError(msg)
        series.extend(SeriesKey(lv.level, a1, a2) for a1, a2 in distinct)

    return HierarchySpec(
        config=cfg,
        levels=tuple(cfg.levels),
        series=tuple(series),
        bottom_ids=bottom_ids,
    )


def series_frame(spec: HierarchySpec) -> pl.DataFrame:
    """The canonical series index as a DataFrame, ready to join against the weights file."""
    return pl.DataFrame(
        {
            "row": list(range(spec.n_series)),
            "Level_id": [s.level_id for s in spec.series],
            "level": [s.level for s in spec.series],
            "Agg_Level_1": [s.agg1 for s in spec.series],
            "Agg_Level_2": [s.agg2 for s in spec.series],
        }
    )
