# Relax the pytorch-lightning pin: the specified one was unsatisfiable

- **Status:** accepted
- **Date:** 2026-07-25

## Context

The scaffolded `pyproject.toml` pinned `pytorch-lightning>=2.6.5,<3` alongside
`neuralforecast>=3.2.0`. `uv sync` failed to resolve:

    neuralforecast==3.2.0 depends on pytorch-lightning>=2.0.0,<2.6.0
    ... your project depends on pytorch-lightning>=2.6.5,<3
    => unsatisfiable

`neuralforecast 3.2.0` is the newest release, so there is no version that satisfies both.

## Decision

Relax to `pytorch-lightning>=2.4,<2.6` — the range `neuralforecast` actually permits — and
record the deviation here rather than silently editing a spec-supplied pin.

Every other pinned version in the brief resolved exactly as specified and is confirmed
installed: duckdb 1.5.5, polars 1.43.0, statsforecast 2.1.1, hierarchicalforecast 1.5.1,
neuralforecast 3.2.0, lightgbm 4.7.0, torch 2.13.0, utilsforecast 0.2.16, on
CPython 3.12.13.

## Consequences

- `uv.lock` is committed with the working resolution.
- If a future `neuralforecast` lifts its cap, the pin can be raised; nothing else depends
  on lightning directly.
