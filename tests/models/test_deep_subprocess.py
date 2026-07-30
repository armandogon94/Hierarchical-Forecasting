"""Torch model tests run out of process so LightGBM never shares its interpreter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_all_deep_models_fit_and_forecast_in_one_torch_only_process() -> None:
    script = r"""
import json
import numpy as np
from models.registry import create_model, load_all_models

names = ["DLinear", "N-HiTS", "PatchTST", "MambaSSM"]
registered = load_all_models(include_deep=True)
assert all(name in registered for name in names), registered
y = np.random.default_rng(1337).poisson(1.0, size=(8, 112)).astype(np.int32)
results = {}
override = {
    "max_steps": 1,
    "val_check_steps": 1,
    "batch_size": 4,
    "valid_batch_size": 4,
    "windows_batch_size": 8,
    "inference_windows_batch_size": 8,
    "input_size": 56,
    "accelerator": "cpu",
    "enable_progress_bar": False,
    "logger": False,
}
for name in names:
    model = create_model(name, hp=override, seed=1337)
    model.fit(y, cutoff=y.shape[1])
    forecast = model.predict(28)
    assert forecast.shape == (8, 28), (name, forecast.shape)
    assert forecast.dtype == np.float64, (name, forecast.dtype)
    assert np.isfinite(forecast).all(), name
    assert (forecast >= 0).all(), name
    assert model.parameter_count > 0, name
    results[name] = {
        "parameter_count": model.parameter_count,
        "device": model.device,
        "library": model.library,
    }
print(json.dumps(results, sort_keys=True))
"""
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/private/tmp/hf-mpl-cache"
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and in-test source
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    payload = json.loads(result.stdout.splitlines()[-1])
    assert set(payload) == {"DLinear", "N-HiTS", "PatchTST", "MambaSSM"}
    assert payload["MambaSSM"]["library"] == "mambapy 1.2.0"
    assert all(row["device"] == "cpu" for row in payload.values())


def test_same_seed_reproduces_dlinear_forecast_in_torch_only_process() -> None:
    script = r"""
import numpy as np
from models.registry import create_model, load_all_models

load_all_models(include_deep=True)
y = np.random.default_rng(1337).poisson(1.0, size=(8, 112)).astype(np.int32)
override = {
    "max_steps": 1,
    "val_check_steps": 1,
    "batch_size": 4,
    "valid_batch_size": 4,
    "windows_batch_size": 8,
    "inference_windows_batch_size": 8,
    "input_size": 56,
    "accelerator": "cpu",
    "enable_progress_bar": False,
    "logger": False,
}
a = create_model("DLinear", hp=override, seed=1337)
b = create_model("DLinear", hp=override, seed=1337)
a.fit(y, cutoff=y.shape[1])
b.fit(y, cutoff=y.shape[1])
assert np.array_equal(a.predict(28), b.predict(28))
"""
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/private/tmp/hf-mpl-cache"
    subprocess.run(  # noqa: S603 -- fixed interpreter and in-test source
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )


def test_deep_module_does_not_reference_the_cuda_mamba_package() -> None:
    text = Path("models/deep.py").read_text(encoding="utf-8")
    assert "from mamba_ssm" not in text
    assert "import mamba_ssm" not in text
    assert "from mambapy.mamba import Mamba, MambaConfig" in text
