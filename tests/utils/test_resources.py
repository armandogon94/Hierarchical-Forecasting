"""Resource-monitor behavior under managed process-enumeration restrictions."""

from __future__ import annotations

import pytest

import utils.resources as resources
from utils.resources import ResourceMonitor, SystemMemoryPressureError


def test_sample_once_keeps_current_process_guard_when_children_are_hidden(
    monkeypatch,
) -> None:
    monitor = ResourceMonitor()

    def denied(*_args, **_kwargs):
        raise PermissionError

    monkeypatch.setattr(monitor._proc, "children", denied)

    assert monitor._sample_once() > 0.0


def test_system_headroom_guard_rejects_less_than_one_quarter_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Memory:
        total = 32 * 1024**3
        available = 7 * 1024**3

    monkeypatch.setattr(resources.psutil, "virtual_memory", _Memory)

    with pytest.raises(SystemMemoryPressureError, match="25%"):
        resources.assert_system_memory_headroom()
