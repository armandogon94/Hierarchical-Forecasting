"""Regression tests for the README evidence figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.ticker import FixedLocator

import scripts.capture_screenshots as figures
from utils.runs import append_jsonl


def _keep_rendered_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[object, object]:
    original_close = plt.close
    monkeypatch.setattr(figures.plt, "close", lambda _figure: None)
    return original_close, figures.plt


def test_reconciliation_delta_plots_only_applicable_table_model_holdout_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    companion = tmp_path / "reconciliation.jsonl"
    applicable = [
        ("BottomUp", 0.0),
        ("MinT(ols)", 0.0012),
        ("MinT(wls_struct)", 0.0),
        ("MinT(wls_var)", 0.0041),
    ]
    rows = [
        {
            "model": "LightGBM-Tweedie (direct)",
            "fold": "holdout",
            "reconciler": reconciler,
            "delta_vs_base": delta,
        }
        for reconciler, delta in applicable
    ]
    rows.extend(
        [
            {
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "TopDown(fp)",
                "delta_vs_base": None,
            },
            {
                "model": "LightGBM-Tweedie (direct)",
                "fold": "fold_4",
                "reconciler": "MinT(ols)",
                "delta_vs_base": -0.5,
            },
            {
                "model": "ADIDA",
                "fold": "holdout",
                "reconciler": "MinT(ols)",
                "delta_vs_base": -0.4,
            },
        ]
    )
    append_jsonl(companion, rows)
    monkeypatch.setattr(figures, "OUT", tmp_path)
    original_close, _ = _keep_rendered_figure(monkeypatch)

    output = figures.fig_reconciliation_delta(
        companion,
        False,
        [
            {
                "reconciler": "BottomUp",
                "origin_weight_status": "NOT RECOMPUTABLE",
                "origin_weight_status_reason": "saved output unavailable",
            }
        ],
    )
    figure = plt.gcf()
    axis = figure.axes[0]
    figure.canvas.draw()

    assert output == tmp_path / "reconciliation_delta.png"
    assert output.is_file()
    assert [tick.get_text() for tick in axis.get_yticklabels()] == [
        reconciler for reconciler, _ in applicable
    ]
    assert [bar.get_width() for bar in axis.patches] == pytest.approx(
        [delta for _, delta in applicable]
    )
    assert axis.get_xlabel() == "WRMSSE delta vs unreconciled (lower is better)"
    annotations = [text.get_text() for text in axis.texts]
    assert annotations == ["+0.0000", "+0.0012", "+0.0000", "+0.0041"]
    assert annotations.count("+0.0000") == 2
    rendered_text = " ".join(
        [axis.get_title(), axis.get_xlabel()]
        + [tick.get_text() for tick in axis.get_yticklabels()]
        + annotations
    ).lower()
    assert "not recomputable" not in rendered_text
    assert "unavailable" not in rendered_text
    assert "not run" not in rendered_text
    assert "error" not in rendered_text
    assert "\N{EM DASH}" not in rendered_text

    original_close(figure)


def test_fold_spread_uses_log_ticks_and_layers_whiskers_above_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = []
    for model, holdout, folds in [
        ("Model A", 0.7, [0.6, 0.7, 0.8, 0.9]),
        ("Model B", 5.3, [4.8, 5.0, 5.2, 5.4]),
    ]:
        rows.append(
            {
                "model": model,
                "fold": "holdout",
                "wrmsse": holdout,
                "level": 1,
                "reconciler": "none",
            }
        )
        rows.extend(
            {
                "model": model,
                "fold": f"fold_{index}",
                "wrmsse": value,
                "level": 1,
                "reconciler": "none",
            }
            for index, value in enumerate(folds, start=1)
        )
    monkeypatch.setattr(figures, "OUT", tmp_path)
    original_close, _ = _keep_rendered_figure(monkeypatch)

    output = figures.fig_fold_spread(rows, False, ["Model A", "Model B"])
    figure = plt.gcf()
    axis = figure.axes[0]
    figure.canvas.draw()

    assert output == tmp_path / "fold_spread.png"
    assert output.is_file()
    assert axis.get_xscale() == "log"
    assert axis.get_xlim() == pytest.approx((0.56, 5.8))
    locator = axis.xaxis.get_major_locator()
    assert isinstance(locator, FixedLocator)
    assert locator.locs == pytest.approx([0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0])
    assert [tick.get_text() for tick in axis.get_xticklabels()] == [
        "0.6",
        "0.8",
        "1.0",
        "1.5",
        "2",
        "3",
        "5",
    ]
    legend = axis.get_legend()
    assert legend is not None
    assert legend._loc == 4

    holdout = next(
        collection for collection in axis.collections if isinstance(collection, PathCollection)
    )
    assert holdout.get_sizes().tolist() == [16]
    errorbar = next(
        container for container in axis.containers if isinstance(container, ErrorbarContainer)
    )
    data_line, cap_lines, bar_collections = errorbar.lines
    assert data_line is not None
    assert data_line.get_zorder() > holdout.get_zorder()
    assert all(cap.get_zorder() > holdout.get_zorder() for cap in cap_lines)
    assert all(bar.get_zorder() > holdout.get_zorder() for bar in bar_collections)
    assert all(cap.get_markeredgewidth() >= 1.2 for cap in cap_lines)

    row_pixels = [
        axis.transData.transform((0.8, row))[1] for row in range(len(axis.get_yticklabels()))
    ]
    assert min(np.diff(sorted(row_pixels))) >= 30
    assert "\N{EM DASH}" not in axis.get_title()

    original_close(figure)
