"""Pydantic models validating every ``cfg/`` file.

A typo in a YAML key fails at LOAD time with a readable error, not at hour two of
a backtest. Nothing in this module reads data or does arithmetic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ── hierarchy_m5.yaml ────────────────────────────────────────────────────────


class LevelSpecModel(BaseModel):
    """One of the twelve M5 aggregation levels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    level: int = Field(ge=1, le=12)
    name: str
    keys: list[str]
    n_series: int = Field(ge=1)


class HierarchyConfig(BaseModel):
    """``cfg/hierarchy_m5.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    total_label: str
    unused_label: str
    levels: list[LevelSpecModel]

    @model_validator(mode="after")
    def _levels_are_1_to_n_in_order(self) -> HierarchyConfig:
        got = [lv.level for lv in self.levels]
        want = list(range(1, len(self.levels) + 1))
        if got != want:
            msg = f"levels must be numbered 1..{len(self.levels)} in order, got {got}"
            raise ValueError(msg)
        if len(self.levels[0].keys) != 0:
            msg = "level 1 must be the grand total (keys: [])"
            raise ValueError(msg)
        for lv in self.levels:
            if len(lv.keys) > 2:
                msg = f"level {lv.level} has {len(lv.keys)} keys; the M5 file holds at most 2"
                raise ValueError(msg)
        return self


# ── workflow_*.yaml ──────────────────────────────────────────────────────────


class DataBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    DATASET: Literal["m5-full", "m5-sample", "synthetic"]
    RAW_DIR: str
    INTERIM_DIR: str
    PROCESSED_DIR: str
    SALES_FILE: str
    CALENDAR_FILE: str
    PRICES_FILE: str
    WEIGHTS_FILE: str
    HOLDOUT_ACTUALS_FILE: str | None = None
    N_TRAIN_DAYS: int = Field(ge=32)
    DUCKDB_MEMORY_LIMIT: str = "16GB"
    DUCKDB_TEMP_DIR: str = "./.duckdb_tmp"


class HierarchyBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    SPEC_FILE: str
    WEIGHT_WINDOW_DAYS: int = Field(ge=1)
    WEIGHT_PARITY_ATOL: float = Field(gt=0)


class BacktestBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    HORIZON: int = Field(ge=1)
    ROLLING_CUTOFFS: list[int]
    HOLDOUT_CUTOFF: int
    HOLDOUT_NAME: str = "holdout"
    PER_MODEL_BUDGET_S: int = Field(gt=0)

    @model_validator(mode="after")
    def _cutoffs_are_increasing_and_before_holdout(self) -> BacktestBlock:
        if sorted(self.ROLLING_CUTOFFS) != self.ROLLING_CUTOFFS:
            msg = f"ROLLING_CUTOFFS must be ascending, got {self.ROLLING_CUTOFFS}"
            raise ValueError(msg)
        if self.ROLLING_CUTOFFS and max(self.ROLLING_CUTOFFS) > self.HOLDOUT_CUTOFF:
            msg = "every rolling cutoff must be <= HOLDOUT_CUTOFF"
            raise ValueError(msg)
        return self


class FeaturesBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    N_ORIGINS: int = Field(ge=1)  # historical origins stacked into the training frame
    ORIGIN_STRIDE: int = Field(ge=1)  # days between consecutive origins


class ModelBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    NAMES: list[str]
    ACCELERATOR: Literal["cpu", "mps", "auto"] = "cpu"
    AUTOETS_MAX_LEVEL: int = 12


class ReconciliationBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    METHODS: list[str]
    COHERENCE_ATOL: float = Field(gt=0)
    MEMORY_CEILING_GB: float = Field(gt=0)
    REDUCED_LEVELS: list[int]


class ResultsBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    RUNS_DIR: str
    REPORTS_DIR: str
    METRICS_FILE: str
    SUSPICIOUS_WRMSSE_BELOW: float


class WorkflowConfig(BaseModel):
    """A full-M5, local-M5-sample, or synthetic workflow declaration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    DATA: DataBlock
    HIERARCHY: HierarchyBlock
    BACKTEST: BacktestBlock
    FEATURES: FeaturesBlock
    MODEL: ModelBlock
    RECONCILIATION: ReconciliationBlock
    RESULTS: ResultsBlock
    SEED: int


# ── loaders ──────────────────────────────────────────────────────────────────


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        msg = f"{path}: expected a YAML mapping at the top level, got {type(loaded).__name__}"
        raise TypeError(msg)
    return loaded


def load_workflow(path: str | Path) -> WorkflowConfig:
    """Load and validate a workflow config. Raises on any unknown or missing key."""
    return WorkflowConfig.model_validate(_read_yaml(path))


def load_hierarchy_config(path: str | Path) -> HierarchyConfig:
    """Load and validate the hierarchy declaration."""
    return HierarchyConfig.model_validate(_read_yaml(path))
