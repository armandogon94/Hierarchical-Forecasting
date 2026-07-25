"""Every cfg file validates against the Pydantic schema. A typo fails at LOAD."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cfg.schema import load_hierarchy_config, load_workflow

WORKFLOWS = sorted(Path("cfg").glob("workflow_*.yaml"))


def test_there_is_at_least_one_workflow_config() -> None:
    assert WORKFLOWS, "cfg/workflow_*.yaml is missing"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_config_validates(path: Path) -> None:
    load_workflow(path)


def test_hierarchy_config_validates_and_declares_twelve_levels() -> None:
    cfg = load_hierarchy_config("cfg/hierarchy_m5.yaml")
    assert len(cfg.levels) == 12
    assert sum(lv.n_series for lv in cfg.levels) == 42_840


def test_level_11_is_keyed_state_then_item() -> None:
    """The gotcha that misaligns 9,147 series. Pinned by a test, not a comment."""
    cfg = load_hierarchy_config("cfg/hierarchy_m5.yaml")
    assert cfg.levels[10].keys == ["state_id", "item_id"]


def test_level_12_is_keyed_item_then_store() -> None:
    cfg = load_hierarchy_config("cfg/hierarchy_m5.yaml")
    assert cfg.levels[11].keys == ["item_id", "store_id"]


def test_full_sample_and_synthetic_configs_have_the_SAME_SHAPE() -> None:
    """Both fixture configs must exercise the same code paths as the full workflow."""
    full = load_workflow("cfg/workflow_m5_full.yaml").model_dump()
    sample = load_workflow("cfg/workflow_m5_sample.yaml").model_dump()
    synthetic = load_workflow("cfg/workflow_synthetic.yaml").model_dump()
    for fixture in (sample, synthetic):
        assert set(full) == set(fixture)
        for block in full:
            if isinstance(full[block], dict):
                assert set(full[block]) == set(fixture[block]), block


def test_full_config_uses_weights_evaluation_not_validation() -> None:
    """Using the validation weights is one of three named causes of a fake score."""
    cfg = load_workflow("cfg/workflow_m5_full.yaml")
    assert cfg.DATA.WEIGHTS_FILE == "weights_evaluation.csv"


def test_fixture_configs_use_distinct_datasets_and_metrics_files() -> None:
    """Fixture numbers must not land in the full-results file or each other's file."""
    full = load_workflow("cfg/workflow_m5_full.yaml")
    sample = load_workflow("cfg/workflow_m5_sample.yaml")
    synthetic = load_workflow("cfg/workflow_synthetic.yaml")
    assert (
        len(
            {
                full.RESULTS.METRICS_FILE,
                sample.RESULTS.METRICS_FILE,
                synthetic.RESULTS.METRICS_FILE,
            }
        )
        == 3
    )
    assert sample.DATA.DATASET == "m5-sample"
    assert synthetic.DATA.DATASET == "synthetic"
    assert full.DATA.DATASET == "m5-full"


def test_no_file_under_data_sample_is_tracked_by_git() -> None:
    """Publication guard: the local M5-derived fixture must never re-enter the index."""
    git = shutil.which("git")
    assert git is not None
    result = subprocess.run(  # noqa: S603 -- fixed read-only git command, no user input.
        [git, "ls-files", "data/sample"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ""


def test_an_unknown_key_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("cfg/workflow_m5_full.yaml").read_text(encoding="utf-8"))
    raw["DATA"]["TYPOED_KEY"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_workflow(p)


def test_descending_cutoffs_are_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("cfg/workflow_m5_full.yaml").read_text(encoding="utf-8"))
    raw["BACKTEST"]["ROLLING_CUTOFFS"] = [1913, 1829]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="ascending"):
        load_workflow(p)


@pytest.mark.parametrize("path", sorted(Path("cfg").glob("hp_*.json")), ids=lambda p: p.name)
def test_hyperparameter_grids_are_dicts_of_lists(path: Path) -> None:
    """Dict-of-lists, cross-producted at runtime (house style §1.2 dialect A)."""
    grid = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(grid, dict) and grid
    for model, params in grid.items():
        assert isinstance(params, dict), model
        for k, v in params.items():
            assert isinstance(v, list) and v, f"{model}.{k} must be a non-empty list"
