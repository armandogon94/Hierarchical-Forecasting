# Download the ungated Nixtla mirror, do not stream and do not use Kaggle

- **Status:** accepted
- **Date:** 2026-07-25

## Context

The M5 originals sit behind a Kaggle login. A Kaggle account, token or click-through
licence would make the repo unreproducible for a reviewer and unrunnable in CI.

The house preference is streaming / remote query over local copies.

## Decision

Download the bundle **once** from the ungated Nixtla GitHub mirror
`https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip`, assert its SHA-256,
and convert CSV to zstd Parquet immediately. Do **not** stream, and do **not** use the
Kaggle API.

Verified live 2026-07-25: HTTP 200, 50,219,189 bytes, downloaded in 3.4 s, sha256
`cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774`.

Streaming is the right default when data is large, changing, or expensive to move. None
of that holds here: the archive is 48 MB, the dataset is frozen and immutable, there is
no rate limit, no schema drift and no expiring token. Remote-querying a GitHub raw URL
buys nothing because it supports no predicate pushdown.

## Consequences

- No credentials anywhere. `make data` works on a bare machine, and CI runs the whole
  pipeline on the committed sample with no network at all.
- The columnar discipline still applies, just *after* download: every stage after 00
  reads Parquet with predicate pushdown and nothing re-parses a CSV.
- `scripts/download_data.py` owns the only network call in the repo, with a hard
  checksum assertion, three bounded retries and an idempotent skip.
- If Nixtla ever moves the file the failure is loud and localised to one script.
