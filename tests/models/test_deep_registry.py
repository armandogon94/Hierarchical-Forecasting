"""The deep architecture catalog is validated before any training starts."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError


def test_catalog_declares_the_four_required_architectures() -> None:
    from cfg.model_registry import load_model_catalog

    catalog = load_model_catalog("cfg/model_registry.yaml")
    assert set(catalog.models) == {"DLinear", "N-HiTS", "PatchTST", "MambaSSM"}


def test_every_entry_carries_publishable_provenance_and_runtime_parameter_count() -> None:
    from cfg.model_registry import load_model_catalog

    catalog = load_model_catalog("cfg/model_registry.yaml")
    for name, spec in catalog.models.items():
        assert spec.name == name
        assert spec.family
        assert spec.backend
        assert spec.checkpoint == "trained_from_scratch"
        assert spec.library
        assert spec.version
        assert spec.parameter_count == "runtime_exact"
        assert spec.training
        assert spec.search_space


def test_mamba_entry_names_mambapy_reimplementation() -> None:
    from cfg.model_registry import load_model_catalog

    spec = load_model_catalog("cfg/model_registry.yaml").models["MambaSSM"]
    assert spec.library == "mambapy"
    assert spec.version == "1.2.0"
    assert "reimplementation" in spec.implementation_note.lower()
    assert "mamba_ssm" in spec.implementation_note


def test_catalog_carries_search_and_final_seed_protocol() -> None:
    from cfg.model_registry import load_model_catalog

    tracking = load_model_catalog("cfg/model_registry.yaml").tracking
    assert tracking.final_seeds == [1337, 2027, 4099]
    assert tracking.search_seeds == [1337, 2027]
    assert tracking.tuning_cutoff == 1801
    assert tracking.tuning_horizon == 28
    assert tracking.n_trials_per_model >= 2


def test_missing_family_is_rejected(tmp_path: Path) -> None:
    from cfg.model_registry import load_model_catalog

    raw = yaml.safe_load(Path("cfg/model_registry.yaml").read_text(encoding="utf-8"))
    del raw["MODELS"]["DLinear"]["FAMILY"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_model_catalog(path)


def test_empty_search_space_is_rejected(tmp_path: Path) -> None:
    from cfg.model_registry import load_model_catalog

    raw = yaml.safe_load(Path("cfg/model_registry.yaml").read_text(encoding="utf-8"))
    raw["MODELS"]["PatchTST"]["SEARCH_SPACE"] = {}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_model_catalog(path)
