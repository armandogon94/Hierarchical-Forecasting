#!/usr/bin/env python
"""Stage 03 -- global LightGBM with a Tweedie objective (direct + recursive)."""

from __future__ import annotations

import sys

from models.gbm import main

if __name__ == "__main__":
    sys.exit(main())
