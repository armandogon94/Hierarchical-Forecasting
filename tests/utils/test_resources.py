"""Resource-monitor behavior under managed process-enumeration restrictions."""

from __future__ import annotations

from utils.resources import ResourceMonitor


def test_sample_once_keeps_current_process_guard_when_children_are_hidden(
    monkeypatch,
) -> None:
    monitor = ResourceMonitor()

    def denied(*_args, **_kwargs):
        raise PermissionError

    monkeypatch.setattr(monitor._proc, "children", denied)

    assert monitor._sample_once() > 0.0
