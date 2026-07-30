# ADR 0015: Registry, local tracking, and process isolation for the deep bakeoff

Status: accepted on 2026-07-30.

## Context

The architecture bakeoff adds DLinear, N-HiTS, PatchTST, and a Mamba-style state-space model to
the existing statistical and LightGBM pipeline. A copied training script per architecture would
make data, scoring, seed, tracking, and resource differences easy to introduce. The repository
also has a measured incompatibility when torch and LightGBM share one process.

The environment has no network and exposes no MPS device inside the sandbox. Raw experiment stores
must remain local and ignored, but a reader still needs an inspectable summary.

## Decision

One validated registry in `cfg/model_registry.yaml` owns each architecture's family, backend,
library version, training parameters, search space, and parameter-count policy. A factory in
`models/deep.py` resolves registry entries through one NeuralForecast adapter, with a small custom
`BaseModel` only for mambapy.

Every model, seed, and fold runs in a fresh child process. The child records the resolved device,
wall time, exact trainable parameter count, and peak RSS before exiting. The orchestrator checks
that at least 25 percent of system memory is available before starting the next child.

MLflow uses the ignored local file store `mlruns/`. Optuna uses the ignored SQLite database
`optuna.db`. Every Optuna seed repeat and every final fold is an MLflow run. Generated JSON and CSV
leaderboards are the small publication boundary.

MambaSSM uses `mambapy==1.2.0`, a pure-PyTorch reimplementation. It is not the authors'
`mamba_ssm` CUDA kernel, so this bakeoff cannot transfer speed claims from the reference kernel.

## Consequences

- Adding another NeuralForecast architecture is a registry entry plus, at most, a small adapter.
- All entrants inherit the same split, scoring, seed, tracking, and release path.
- Process startup adds wall time, which is measured as workflow overhead but excluded from model
  fit time.
- The sandbox records CPU fallback because MPS is unavailable. No MPS number is inferred.
- Raw trial history remains resumable locally without making a large tracking directory public.
- The generated export can distinguish temporal fold spread from seed uncertainty and can refuse
  a winner claim when the measured gap does not clear the preregistered spread rule.
