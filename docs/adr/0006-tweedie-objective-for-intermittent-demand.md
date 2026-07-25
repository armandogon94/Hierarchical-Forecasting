# Use a Tweedie objective for the gradient-boosted model

- **Status:** accepted
- **Date:** 2026-07-25

## Context

MEASURED: **68.0% of the 59,181,090 daily observations are exactly zero.** An L2
objective assumes errors are symmetric around a conditional mean; here that mean is a
value the series almost never takes. Optimising squared error on zero-inflated counts
produces forecasts that are systematically wrong in a specific way — smeared positive
mass across days that will be zero.

## Decision

`objective="tweedie"` with `tweedie_variance_power` in the committed grid
(`cfg/hp_lightgbm.json`, currently 1.1).

The Tweedie distribution with `1 < p < 2` is a compound Poisson-gamma: a point mass at
zero plus a continuous positive part. That is the generative story of intermittent retail
demand almost exactly — a random number of purchase events, each of random size.

Every hyperparameter lives in `cfg/hp_lightgbm.json`. There are none in Python, and a
grep in the verification step enforces it.

## Consequences

- Forecasts are non-negative by construction of the objective, and clipped at zero anyway.
- The measured result supports the choice: `LightGBM-Tweedie (direct)` beats
  `SeasonalNaive(7)` by a wide margin on the holdout, and beats the entire Croston family
  which was purpose-built for intermittency.
- **No GPU.** LightGBM ships CPU-only wheels on macOS arm64; there is no Metal backend.
  Any claim of GPU-accelerated boosting here would be factually wrong.
