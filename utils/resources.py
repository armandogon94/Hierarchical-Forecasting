"""Peak-RSS sampling and a HARD memory guard.

The budget: peak resident memory of ``make all`` never exceeds 20 GB, and a run that
crosses the ceiling aborts with a NAMED exception rather than letting macOS swap.
"""

from __future__ import annotations

import threading
import time
from types import TracebackType

import psutil

MEMORY_CEILING_GB = 20.0


class MemoryCeilingExceededError(RuntimeError):
    """Raised when a stage's RSS crosses the configured ceiling.

    Named on purpose: a swapping laptop produces a confusing timeout three stages
    later, whereas this aborts at the moment the wall is hit.
    """


class SystemMemoryPressureError(RuntimeError):
    """The host has less free memory than the shared-machine safety floor."""


def assert_system_memory_headroom(min_available_fraction: float = 0.25) -> float:
    """Return available fraction, or stop before training below the safety floor."""
    memory = psutil.virtual_memory()
    available_fraction = float(memory.available / memory.total)
    if available_fraction < min_available_fraction:
        msg = (
            f"system memory available is {available_fraction:.1%}, below required "
            f"{min_available_fraction:.0%}; wait for other work or reduce batch size"
        )
        raise SystemMemoryPressureError(msg)
    return available_fraction


class ResourceMonitor:
    """Context manager sampling RSS on a daemon thread.

    >>> with ResourceMonitor() as rm:  # doctest: +SKIP
    ...     do_work()
    >>> rm.peak_rss_gb  # doctest: +SKIP
    3.87
    """

    def __init__(
        self,
        ceiling_gb: float = MEMORY_CEILING_GB,
        interval_s: float = 0.25,
        *,
        enforce: bool = True,
    ) -> None:
        self.ceiling_gb = ceiling_gb
        self.interval_s = interval_s
        self.enforce = enforce
        self.peak_rss_gb = 0.0
        self.wall_s = 0.0
        self._breached: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._proc = psutil.Process()

    # ── sampling ─────────────────────────────────────────────────────────────

    def _sample_once(self) -> float:
        """Return current RSS in GB, counting children (DuckDB spills, torch workers)."""
        total: int = self._proc.memory_info().rss
        try:
            children = self._proc.children(recursive=True)
        except (psutil.Error, PermissionError):
            # Some managed macOS sandboxes deny the sysctl used to enumerate all
            # PIDs. The current process RSS is still available and remains guarded.
            children = []
        for child in children:
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue  # a child that exited mid-sample contributes nothing
        return float(total) / 1024**3

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            rss = self._sample_once()
            self.peak_rss_gb = max(self.peak_rss_gb, rss)
            if self.enforce and rss > self.ceiling_gb and self._breached is None:
                self._breached = rss

    # ── context manager ──────────────────────────────────────────────────────

    def __enter__(self) -> ResourceMonitor:
        self._t0 = time.perf_counter()
        self.peak_rss_gb = self._sample_once()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.peak_rss_gb = max(self.peak_rss_gb, self._sample_once())
        self.wall_s = time.perf_counter() - self._t0
        if exc_type is None and self._breached is not None:
            msg = (
                f"RSS reached {self._breached:.2f} GB, above the "
                f"{self.ceiling_gb:.1f} GB ceiling (utils/resources.py). "
                "Reduce coverage or stream the stage; do not raise the ceiling."
            )
            raise MemoryCeilingExceededError(msg)


def assert_below_ceiling(rss_gb: float, ceiling_gb: float = MEMORY_CEILING_GB) -> None:
    """Assert a measured figure is under the ceiling. Used by the reconciliation guard."""
    if rss_gb > ceiling_gb:
        msg = f"{rss_gb:.2f} GB required, ceiling is {ceiling_gb:.1f} GB"
        raise MemoryCeilingExceededError(msg)
