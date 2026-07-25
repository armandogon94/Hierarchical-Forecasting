#!/usr/bin/env python
"""Stage 05 -- reconcile the saved base forecasts across all 12 levels."""

from __future__ import annotations

import sys

from reconciliation.run import main

if __name__ == "__main__":
    sys.exit(main())
