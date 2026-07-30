"""Shared NeuralForecast adapter for the temporal architecture bakeoff.

DLinear, N-HiTS, and PatchTST use maintained NeuralForecast 3.2.0 models.
MambaSSM uses mambapy 1.2.0 behind the same NeuralForecast training loop. The
mambapy implementation is pure PyTorch and is not the authors' CUDA kernel.
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import polars as pl
import torch
from mambapy.mamba import Mamba, MambaConfig
from neuralforecast import NeuralForecast
from neuralforecast.common._base_model import BaseModel
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NHITS, DLinear, PatchTST
from numpy.typing import NDArray
from torch import Tensor, nn

from cfg.model_registry import ModelDefinition, load_model_catalog
from models.protocols import Forecaster
from models.registry import register
from utils.seeding import set_seed


class DeepModelNotFittedError(RuntimeError):
    """A deep forecast was requested before the model was fitted."""


class MambaForecastModel(BaseModel):
    """Direct multi-horizon Mamba forecaster using NeuralForecast's data loop."""

    EXOGENOUS_FUTR = False
    EXOGENOUS_HIST = False
    EXOGENOUS_STAT = False
    MULTIVARIATE = False
    RECURRENT = False

    def __init__(
        self,
        *,
        h: int,
        input_size: int,
        d_model: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        expand_factor: int = 2,
        d_conv: int = 4,
        pscan: bool = True,
        use_cuda: bool = False,
        max_steps: int = 100,
        learning_rate: float = 0.001,
        num_lr_decays: int = -1,
        early_stop_patience_steps: int = -1,
        val_check_steps: int = 25,
        batch_size: int = 64,
        valid_batch_size: int | None = None,
        windows_batch_size: int = 256,
        inference_windows_batch_size: int = 1024,
        step_size: int = 1,
        scaler_type: str = "standard",
        random_seed: int = 1337,
        alias: str | None = None,
        **trainer_kwargs: Any,
    ) -> None:
        super().__init__(
            h=h,
            input_size=input_size,
            loss=MAE(),
            valid_loss=None,
            learning_rate=learning_rate,
            max_steps=max_steps,
            val_check_steps=val_check_steps,
            batch_size=batch_size,
            valid_batch_size=valid_batch_size,
            windows_batch_size=windows_batch_size,
            inference_windows_batch_size=inference_windows_batch_size,
            start_padding_enabled=False,
            step_size=step_size,
            num_lr_decays=num_lr_decays,
            early_stop_patience_steps=early_stop_patience_steps,
            scaler_type=scaler_type,
            random_seed=random_seed,
            alias=alias,
            **trainer_kwargs,
        )
        config = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            expand_factor=expand_factor,
            d_conv=d_conv,
            pscan=pscan,
            use_cuda=use_cuda,
        )
        self.input_projection = nn.Linear(1, d_model)
        self.sequence = Mamba(config)
        self.output_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, h)

    def forward(self, windows_batch: dict[str, Tensor]) -> Tensor:
        """Map one scaled input window directly to the full forecast horizon."""
        insample_y = windows_batch["insample_y"]
        encoded = self.sequence(self.input_projection(insample_y))
        forecast = self.output_projection(self.output_norm(encoded[:, -1, :]))
        return cast(
            Tensor,
            forecast.reshape(
                len(insample_y),
                self.h,
                self.loss.outputsize_multiplier,
            ),
        )


class DeepForecaster:
    """One registry-driven adapter for all four deep architecture families."""

    def __init__(
        self,
        specification: ModelDefinition,
        hp: dict[str, Any] | None = None,
        seed: int = 1337,
    ) -> None:
        self.specification = specification
        self.seed = seed
        self.hp = {**specification.training, **(hp or {})}
        self._validation_size = int(self.hp.pop("validation_size", 0))
        self._horizon = int(self.hp.pop("horizon"))
        self._device = self._resolve_device(str(self.hp.pop("accelerator", "auto")))
        self.hp["accelerator"] = self._device
        self.hp["random_seed"] = seed
        self.hp["alias"] = specification.name
        self.hp.setdefault("enable_model_summary", False)
        self._model = self._build_model()
        self._parameter_count: int = sum(
            int(parameter.numel())
            for parameter in self._model.parameters()
            if parameter.requires_grad
        )
        self._neural_forecast: NeuralForecast | None = None
        self._n_series: int | None = None

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested not in {"auto", "cpu", "mps"}:
            msg = f"deep accelerator must be auto, cpu, or mps, received {requested!r}"
            raise ValueError(msg)
        if requested == "cpu":
            return "cpu"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _build_model(self) -> BaseModel:
        params = dict(self.hp)
        params["h"] = self._horizon
        params["input_size"] = int(params["input_size"])
        if self.specification.name == "DLinear":
            return DLinear(**params)
        if self.specification.name == "N-HiTS":
            width = int(params.pop("mlp_width"))
            n_blocks = list(params["n_blocks"])
            params["mlp_units"] = [[width, width] for _ in n_blocks]
            return NHITS(**params)
        if self.specification.name == "PatchTST":
            return PatchTST(**params)
        if self.specification.name == "MambaSSM":
            return MambaForecastModel(**params)
        msg = f"unsupported deep registry entry {self.specification.name!r}"
        raise ValueError(msg)

    @property
    def name(self) -> str:
        """Stable results-table label."""
        return self.specification.name

    @property
    def device(self) -> str:
        """Resolved training device, including a measured CPU fallback."""
        return self._device

    @property
    def parameter_count(self) -> int:
        """Exact number of trainable parameters in the constructed model."""
        return self._parameter_count

    @property
    def library(self) -> str:
        """Library and exact version that implement this entrant."""
        return f"{self.specification.library} {self.specification.version}"

    @property
    def family(self) -> str:
        """Architecture family declared by the registry."""
        return self.specification.family

    @property
    def implementation_note(self) -> str:
        """Publishable implementation distinction from the registry."""
        return self.specification.implementation_note

    @property
    def resolved_params(self) -> dict[str, Any]:
        """Complete resolved training configuration."""
        return {
            **self.hp,
            "horizon": self._horizon,
            "validation_size": self._validation_size,
            "seed": self.seed,
        }

    def fit(self, y_train: NDArray[np.int32], cutoff: int) -> None:
        """Fit one global model over all bottom-level target histories."""
        if y_train.ndim != 2:
            msg = f"{self.name} requires a two-dimensional panel"
            raise ValueError(msg)
        if y_train.shape[1] != cutoff:
            msg = f"{self.name} received cutoff {cutoff} for {y_train.shape[1]} training columns"
            raise ValueError(msg)
        minimum_days = int(self.hp["input_size"]) + self._horizon
        if cutoff < minimum_days:
            msg = f"{self.name} needs at least {minimum_days} training days"
            raise ValueError(msg)

        set_seed(self.seed, include_torch=True)
        n_series, n_days = y_train.shape
        long_frame = pl.DataFrame(
            {
                "unique_id": np.repeat(np.arange(n_series, dtype=np.int32), n_days),
                "ds": np.tile(np.arange(n_days, dtype=np.int32), n_series),
                "y": y_train.reshape(-1).astype(np.float32),
            }
        )
        self._neural_forecast = NeuralForecast(models=[self._model], freq=1)
        self._neural_forecast.fit(
            df=long_frame,
            val_size=self._validation_size,
            verbose=False,
        )
        self._n_series = n_series
        del long_frame
        gc.collect()

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Return bottom-level forecasts in deterministic series and time order."""
        if self._neural_forecast is None or self._n_series is None:
            msg = f"{self.name}: fit() must be called before predict()"
            raise DeepModelNotFittedError(msg)
        if horizon != self._horizon:
            msg = f"{self.name} was configured for horizon {self._horizon}, received {horizon}"
            raise ValueError(msg)
        forecast = self._neural_forecast.predict(verbose=False)
        if isinstance(forecast, pl.DataFrame):
            ordered = forecast.sort(["unique_id", "ds"])
            values = ordered.get_column(self.name).to_numpy()
        else:
            ordered = forecast.sort_values(["unique_id", "ds"])
            values = ordered[self.name].to_numpy()
        expected_rows = self._n_series * horizon
        if len(values) != expected_rows:
            msg = f"{self.name} returned {len(values)} rows, expected {expected_rows}"
            raise ValueError(msg)
        output = values.reshape(self._n_series, horizon).astype(np.float64)
        if not np.isfinite(output).all():
            msg = f"{self.name} produced a non-finite forecast"
            raise ValueError(msg)
        return np.clip(output, 0.0, None)

    def release(self) -> None:
        """Release model state before the next architecture is constructed."""
        self._neural_forecast = None
        if self._device == "mps":
            torch.mps.empty_cache()
        gc.collect()


def _factory_for(specification: ModelDefinition) -> Callable[..., Forecaster]:
    def factory(hp: dict[str, Any] | None = None, seed: int = 1337) -> Forecaster:
        return DeepForecaster(specification, hp=hp, seed=seed)

    factory.__name__ = f"create_{specification.name.lower().replace('-', '_')}"
    return factory


_CATALOG = load_model_catalog()
for _model_name, _specification in _CATALOG.models.items():
    register(_model_name)(_factory_for(_specification))


def main(argv: list[str] | None = None) -> int:
    """Stage 04 delegates to the shared backtest engine in a torch-only process."""
    from backtest.engine import main as engine_main

    args = argv if argv is not None else sys.argv[1:]
    if not any(argument in ("-m", "--models") for argument in args):
        args = [*args, "-m", ",".join(_CATALOG.models)]
    if "--needs-torch" not in args:
        args = [*args, "--needs-torch"]
    return engine_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
