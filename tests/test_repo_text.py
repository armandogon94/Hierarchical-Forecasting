"""House-style guards that read the Git index rather than a hand-kept file list."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EM_DASH = chr(0x2014)


def tracked_paths() -> list[Path]:
    """Every path in the Git index, NUL-separated so a space in a name cannot split it."""
    out = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    return [Path(p) for p in out.stdout.decode().split("\0") if p]


def test_tracked_text_contains_no_em_dash() -> None:
    """No tracked text file may contain U+2014.

    The check covers generators as well as prose: a template string, an axis label, or a
    table header that would re-emit the character lives in a tracked source file, so it
    fails here before the next regeneration can put it back into an artifact.
    """
    offenders: dict[str, int] = {}
    for relative in tracked_paths():
        try:
            text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # Parquet, PNG: binary, carries no prose to check.
        except FileNotFoundError:
            # git still lists a deleted path until the deletion is staged. A file that
            # is not on disk carries no text, so there is nothing here to check.
            continue
        count = text.count(EM_DASH)
        if count:
            offenders[str(relative)] = count

    assert offenders == {}, f"tracked text contains U+2014: {offenders}"
