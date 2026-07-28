# Publish CPU numbers; MPS is a separate local benchmark

- **Status:** accepted
- **Date:** 2026-07-25

## Context

Apple MPS is available on the development machine. Linux containers on macOS have **no**
MPS, so CI and Docker cannot reproduce an MPS-trained result at all.

A locally-MPS-trained model and a container-trained model are *different runs*. Shipping
both without saying which produced the headline number would destroy the repo's
credibility more effectively than having no neural row at all.

## Decision

- `MODEL.ACCELERATOR: cpu` in every committed config; `FORECAST_ACCELERATOR=cpu` is
  exported by the Makefile and pinned in CI and Docker.
- MPS may be used **only** by a local device benchmark, whose output is a device
  comparison, never a results-table row. That benchmark is not implemented.
- The published neural number, if and when one exists, is the CPU one.

Calibration from the owner's measured hardware facts (do not re-benchmark): MPS beats CPU
by ~1.9x on dense 2048^3 matmul, and `torch.get_num_threads()` defaults to 4. 1.9x is the
**ceiling** for a matmul-bound workload; N-HiTS over 30,490 short series is
launch-overhead-bound, so a *slower* MPS result is the likely outcome.

## Consequences

- Any reviewer can reproduce the headline numbers on Linux with no Apple hardware.
- `torch.nn.MultiheadAttention` must never be used on MPS in torch 2.13.0: it stalls
  outright. Use `torch.nn.functional.scaled_dot_product_attention`. N-HiTS is MLP-based
  and unaffected.
- One device per process, always. See ADR 0012 for the related and much sharper crash.
