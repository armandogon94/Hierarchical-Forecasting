"""One seed, threaded everywhere. House rule: a single top-level ``SEED``."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, *, include_torch: bool = False) -> np.random.Generator:
    """Seed ``random`` and ``numpy``; seed ``torch`` ONLY when explicitly asked.

    ``include_torch`` defaults to False and that default is load-bearing, not a
    performance tweak.

    MEASURED on this machine, 2026-07-25 (torch 2.13.0, lightgbm 4.7.0, macOS
    arm64): importing torch before LightGBM trains makes ``lgb.train`` die with
    **SIGSEGV (exit 139)**, silently and with no traceback. Both libraries link
    their own ``libomp``, and two OpenMP runtimes in one process is a hard crash.
    Reproduced minimally: ``import torch`` then a 300,000 x 30 ``lgb.train`` ->
    exit 139; the same train without torch -> exit 0.

    So the GBM stage must never load torch, which means seeding must not load it
    either. Only a neural stage, in its own process, passes ``include_torch=True``.
    ``docs/adr/0012``.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- legacy global seed is what lightgbm/statsforecast read

    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    return np.random.default_rng(seed)
