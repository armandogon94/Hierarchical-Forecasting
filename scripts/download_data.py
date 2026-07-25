#!/usr/bin/env python
"""Fetch the M5 bundle from the UNGATED Nixtla GitHub mirror.

No Kaggle account, no DUA, no API key, no click-through licence. The archive is
48 MB, frozen and immutable, so we download once and convert to Parquet rather
than remote-querying a raw GitHub URL that offers no predicate pushdown
(docs/adr/0001).

A corrupted byte must fail HERE with a named exception -- not as a confusing
traceback three stages later (acceptance criterion #1).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import zipfile
from pathlib import Path

import httpx

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
SHA256 = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"
EXPECTED_BYTES = 50_219_189
EXPECTED_MEMBERS = 8
MAX_ATTEMPTS = 3
CHUNK = 1 << 20


class ChecksumMismatchError(RuntimeError):
    """The downloaded archive does not hash to the expected SHA-256.

    Named on purpose. `except Exception: pass` around a download is how a silently
    truncated file becomes an inexplicable KeyError in the feature builder.
    """


class DownloadFailedError(RuntimeError):
    """Every bounded retry attempt failed."""


class ArchiveLayoutError(RuntimeError):
    """The archive did not contain the expected number of members."""


def sha256_of(path: Path) -> str:
    """Streaming SHA-256 so a 48 MB file never lands in memory twice."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, *, attempts: int = MAX_ATTEMPTS) -> None:
    """Download with a bounded retry and exponential backoff. Writes atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp,
                part.open("wb") as fh,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes(CHUNK):
                    fh.write(chunk)
            part.replace(dest)
        except (httpx.HTTPError, OSError) as exc:
            last = exc
            print(f"  attempt {attempt}/{attempts} failed: {exc}", file=sys.stderr)
            part.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(2**attempt)
        else:
            return

    msg = f"download failed after {attempts} attempts: {last}"
    raise DownloadFailedError(msg)


def verify(dest: Path, expected_sha: str = SHA256) -> str:
    """Hard checksum assertion. Deletes the bad file so no later stage trips on it."""
    got = sha256_of(dest)
    if got != expected_sha:
        size = dest.stat().st_size
        dest.unlink(missing_ok=True)
        msg = (
            f"sha256 mismatch for {dest} ({size:,} bytes, expected {EXPECTED_BYTES:,})\n"
            f"  expected {expected_sha}\n  got      {got}\n"
            "The corrupt file has been deleted. Re-run to download it again."
        )
        raise ChecksumMismatchError(msg)
    return got


def extract(archive: Path, out_dir: Path) -> list[str]:
    """Extract the flat archive (no top-level directory) and assert the member count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if len(names) != EXPECTED_MEMBERS:
            msg = f"expected {EXPECTED_MEMBERS} files in {archive.name}, found {len(names)}: {names}"
            raise ArchiveLayoutError(msg)
        zf.extractall(out_dir)  # noqa: S202 -- member names asserted flat above
    return sorted(names)


def main(argv: list[str] | None = None) -> int:
    """Idempotent fetch + verify + extract. Returns a shell exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="data/raw/m5.zip", help="archive path")
    ap.add_argument("--extract-to", default="data/raw/m5", help="extraction directory")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--sha256", default=SHA256)
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args(argv)

    dest = Path(args.dest)

    # Idempotency: present AND correct -> do nothing at all.
    if dest.is_file() and sha256_of(dest) == args.sha256:
        print(f"SKIP: {dest} present, sha256 matches.")
    else:
        if dest.is_file():
            print(f"REDOWNLOAD: {dest} present but checksum differs.")
        print(f"GET  {args.url}")
        t0 = time.perf_counter()
        download(args.url, dest)
        got = verify(dest, args.sha256)
        size = dest.stat().st_size
        print(f"OK   {size:,} bytes in {time.perf_counter() - t0:.1f} s")
        print(f"     sha256 {got}")

    if not args.no_extract:
        names = extract(dest, Path(args.extract_to))
        total = sum((Path(args.extract_to) / n).stat().st_size for n in names)
        print(f"OK   {len(names)} files in {args.extract_to}/ ({total:,} bytes uncompressed)")
        for n in names:
            print(f"       {n}")

    print("NEXT: python 00_prepare_data.py -c cfg/workflow_m5_full.yaml")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ChecksumMismatchError, DownloadFailedError, ArchiveLayoutError) as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
