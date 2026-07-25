# Document libomp as a macOS prerequisite and fail with the fix in the message

- **Status:** accepted
- **Date:** 2026-07-25

## Context

The `lightgbm 4.7.0` macOS-arm64 wheel links `@rpath/libomp.dylib` and does **not**
bundle it. Without Homebrew's libomp, `import lightgbm` dies with a bare `OSError` whose
text says nothing about the cause or the cure. The manylinux wheels have no such
requirement, so CI and Docker are unaffected — which makes the failure look like a
mysterious "works in CI, not on my Mac".

## Decision

- `models/gbm.py` wraps the import and converts the `OSError` into a
  `LightGBMImportError` whose message contains literally `brew install libomp`.
- The README and `make setup` both state the prerequisite, and both note that Linux
  reviewers can ignore it.

## Consequences

- A first-time macOS user gets a one-line fix instead of a stack trace.
- The `.github/workflows/ci.yml` macOS job runs `brew install libomp` before `uv sync`.
- Already satisfied on the development machine at
  `/opt/homebrew/opt/libomp/lib/libomp.dylib`.
