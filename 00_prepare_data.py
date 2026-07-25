#!/usr/bin/env python
"""Stage 00 -- CSV to columnar Parquet. Thin shim; the work lives in datasets/prepare.py."""

from __future__ import annotations

import sys

from datasets.prepare import main

if __name__ == "__main__":
    sys.exit(main())
