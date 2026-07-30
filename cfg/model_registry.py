"""Validated configuration for the temporal architecture registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SearchParameter(BaseModel):
    """One validated Optuna search dimension."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["categorical", "float", "int"]
    values: list[Any] | None = None
    low: float | int | None = None
    high: float | int | None = None
    log: bool = False
    step: float | int | None = None

    @model_validator(mode="after")
    def _validate_domain(self) -> SearchParameter:
        if self.type == "categorical":
            if not self.values:
                msg = "categorical search parameters require non-empty values"
                raise ValueError(msg)
            if any(value is None for value in self.values):
                msg = "categorical search values cannot contain null"
                raise ValueError(msg)
            if self.low is not None or self.high is not None:
                msg = "categorical search parameters cannot declare bounds"
                raise ValueError(msg)
            return self

        if self.values is not None:
            msg = "numeric search parameters cannot declare categorical values"
            raise ValueError(msg)
        if self.low is None or self.high is None:
            msg = "numeric search parameters require low and high bounds"
            raise ValueError(msg)
        if self.low >= self.high:
            msg = "numeric search parameter low must be below high"
            raise ValueError(msg)
        if self.log and self.step is not None:
            msg = "a logarithmic search parameter cannot also declare a step"
            raise ValueError(msg)
        return self


class ModelDefinition(BaseModel):
    """One model entry with provenance, construction data, and search space."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    family: str
    adapter: Literal["neuralforecast", "mambapy"]
    backend: str
    checkpoint: Literal["trained_from_scratch"]
    library: str
    version: str
    implementation_note: str
    parameter_count: Literal["runtime_exact"]
    training: dict[str, Any]
    search_space: dict[str, SearchParameter]

    @model_validator(mode="after")
    def _validate_publishable_fields(self) -> ModelDefinition:
        text_fields = (
            self.name,
            self.family,
            self.backend,
            self.library,
            self.version,
            self.implementation_note,
        )
        if any(not value.strip() for value in text_fields):
            msg = "publishable model provenance fields cannot be blank"
            raise ValueError(msg)
        if not self.training:
            msg = "training configuration cannot be empty"
            raise ValueError(msg)
        if not self.search_space:
            msg = "search space cannot be empty"
            raise ValueError(msg)
        return self


class TrackingDefinition(BaseModel):
    """Local tracking paths and the fixed seed and tuning protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mlflow_dir: Path
    optuna_db: Path
    experiment_name: str
    final_seeds: list[int] = Field(min_length=2)
    search_seeds: list[int] = Field(min_length=2)
    tuning_cutoff: int = Field(ge=56)
    tuning_horizon: int = Field(ge=1)
    n_trials_per_model: int = Field(ge=2)

    @model_validator(mode="after")
    def _validate_local_protocol(self) -> TrackingDefinition:
        if "://" in self.mlflow_dir.as_posix() or "://" in self.optuna_db.as_posix():
            msg = "tracking locations must be local paths"
            raise ValueError(msg)
        if len(set(self.final_seeds)) != len(self.final_seeds):
            msg = "final seeds must be distinct"
            raise ValueError(msg)
        if len(set(self.search_seeds)) != len(self.search_seeds):
            msg = "search seeds must be distinct"
            raise ValueError(msg)
        if not self.experiment_name.strip():
            msg = "experiment name cannot be blank"
            raise ValueError(msg)
        return self


class ModelCatalog(BaseModel):
    """The complete architecture bakeoff registry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, ModelDefinition]
    tracking: TrackingDefinition

    @model_validator(mode="after")
    def _validate_registry_keys(self) -> ModelCatalog:
        mismatches = [key for key, value in self.models.items() if key != value.name]
        if mismatches:
            msg = f"model registry keys must match NAME: {mismatches}"
            raise ValueError(msg)
        return self


def _lower_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key).lower(): _lower_keys(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lower_keys(item) for item in value]
    return value


def load_model_catalog(path: str | Path = "cfg/model_registry.yaml") -> ModelCatalog:
    """Load and validate the architecture registry before training starts."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = "model registry root must be a mapping"
        raise TypeError(msg)
    raw_models = raw.get("MODELS", raw.get("models"))
    raw_tracking = raw.get("TRACKING", raw.get("tracking"))
    if not isinstance(raw_models, dict) or not isinstance(raw_tracking, dict):
        msg = "model registry requires MODELS and TRACKING mappings"
        raise TypeError(msg)
    normalized = {
        "models": {str(name): _lower_keys(value) for name, value in raw_models.items()},
        "tracking": _lower_keys(raw_tracking),
    }
    return ModelCatalog.model_validate(normalized)
