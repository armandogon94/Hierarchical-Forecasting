"""One seed, threaded everywhere. House rule: a single top-level ``SEED``."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed ``random``, ``numpy``, ``torch`` (if importable) and return a Generator.

    ``torch`` is imported lazily: the classical and GBM stages must not pay a
    multi-second torch import, and importing torch in a CPU-only process that
    later touches MPS in the same interpreter is the documented deadlock.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- legacy global seed is what lightgbm/statsforecast read

    try:
        import torch
    except ImportError:  # torch is optional for every stage except 04_train_deep
        pass
    else:
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    return np.random.default_rng(seed)
