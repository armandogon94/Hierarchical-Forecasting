# torch and LightGBM in one process is a SIGSEGV: enforce one framework per process

- **Status:** accepted
- **Date:** 2026-07-25

## Context

`03_train_gbm.py` died with **exit 139 (SIGSEGV)** — no traceback, no OOM, nothing in the
log after `engine.context`. It cost a full debugging cycle because a silent segfault looks
like anything: a killed process, a hung stage, a corrupt file.

## Reproduction (minimal, this machine, 2026-07-25)

    torch 2.13.0, lightgbm 4.7.0, macOS arm64, Python 3.12.13

    import torch; lgb.train(...)   ->  exit 139
    lgb.train(...) alone           ->  exit 0

on a 300,000 x 30 float32 dataset, 100 rounds. Both libraries link their own `libomp`,
and two OpenMP runtimes in one process is a hard crash rather than a warning.

The trigger was innocuous: `utils/seeding.set_seed()` lazily imported torch on **every**
stage so it could call `torch.manual_seed`. The GBM stage was therefore loading torch
before LightGBM without anyone intending it.

## Decision

Two changes, both structural rather than a workaround:

1. `set_seed(seed, include_torch=False)` — torch seeding is **opt-in**. Only the neural
   stage passes `include_torch=True`, in its own process.
2. `models/gbm.py` calls `_assert_no_torch_loaded()` before training and raises a named
   `OpenMPConflictError` if `torch` is in `sys.modules`. A silent segfault becomes a
   message naming the cause and the fix.

`models.registry.load_all_models(include_deep=False)` will not even import `models/deep.py`
unless asked, so the registry cannot drag torch in either.

We deliberately did **not** set `KMP_DUPLICATE_LIB_OK=TRUE`. That suppresses the runtime's
own guard and trades a reproducible crash for silent memory corruption.

## Consequences

- `make gbm` and `make deep` are separate targets that must never be merged, and the
  Makefile says why at the `deep` target.
- This generalises the brief's existing "one device per process" rule from MPS-vs-CPU to
  "one numerical framework per process", which is the real constraint.
- Any future stage combining a torch model with a LightGBM model has to communicate
  through files on disk, not through one interpreter.
