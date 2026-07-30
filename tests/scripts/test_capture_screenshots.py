"""Regression tests for the README evidence figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.container import ErrorbarContainer

import scripts.capture_screenshots as figures
from utils.runs import append_jsonl


def test_figure_rows_merge_full_panel_architecture_archive(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    archive = tmp_path / "architecture_bakeoff_measurements.jsonl"
    append_jsonl(metrics, [{"dataset": "m5-full", "model": "AllZeros"}])
    append_jsonl(
        archive,
        [{"dataset": "m5-full", "model": "LightGBM-Tweedie (direct)"}],
    )

    rows = figures.figure_rows(metrics, "m5-full")

    assert [row["model"] for row in rows] == [
        "AllZeros",
        "LightGBM-Tweedie (direct)",
    ]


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
            "coherence": 0.0,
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
            row
            for level in range(1, 13)
            for row in [
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "none",
                    "level": level,
                    "rmsse": 0.5,
                },
                *[
                    {
                        "model": "LightGBM-Tweedie (direct)",
                        "fold": "holdout",
                        "reconciler": reconciler,
                        "level": level,
                        "rmsse": 0.5 + delta,
                    }
                    for reconciler, delta in applicable
                ],
            ]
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
    annotations = [text.get_text() for text in axis.texts if text.get_text().startswith("+")]
    assert annotations == ["+0.0000", "+0.0012", "+0.0000", "+0.0041"]
    assert annotations.count("+0.0000") == 2
    residual_annotations = [
        text.get_text() for text in axis.texts if text.get_text().startswith("residual ")
    ]
    assert residual_annotations == ["residual 0.0e+00"] * 4
    assert (
        axis.get_title(loc="left")
        == "Every runnable reconciler is coherent; none improves holdout WRMSSE"
    )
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


def test_reconciliation_delta_excludes_not_recomputable_metric_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    companion = tmp_path / "reconciliation.jsonl"
    append_jsonl(
        companion,
        [
            {
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "BottomUp",
                "delta_vs_base": 0.0,
                "coherence": 0.0,
            },
            {
                "model": "LightGBM-Tweedie (direct)",
                "fold": "holdout",
                "reconciler": "MinT(ols)",
                "delta_vs_base": 0.01,
                "coherence": 0.0,
            },
        ],
    )
    metric_rows = []
    for level in range(1, 13):
        metric_rows.extend(
            [
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "none",
                    "level": level,
                    "rmsse": 0.5,
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "BottomUp",
                    "level": level,
                    "rmsse": 0.5,
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "MinT(ols)",
                    "level": level,
                    "rmsse": 0.51,
                    "origin_weight_status": "NOT RECOMPUTABLE",
                },
            ]
        )
    monkeypatch.setattr(figures, "OUT", tmp_path)
    original_close, _ = _keep_rendered_figure(monkeypatch)

    output = figures.fig_reconciliation_delta(
        companion,
        False,
        metric_rows,
    )
    figure = plt.gcf()
    axis = figure.axes[0]

    assert output == tmp_path / "reconciliation_delta.png"
    assert [tick.get_text() for tick in axis.get_yticklabels()] == ["BottomUp"]
    assert [bar.get_width() for bar in axis.patches] == pytest.approx([0.0])

    original_close(figure)


def test_fold_spread_uses_log_ticks_and_layers_whiskers_above_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = []
    for model, holdout, folds in [
        ("LightGBM-Tweedie (direct)", 0.7, [0.6, 0.7, 0.8, 0.9]),
        ("Other model", 5.3, [4.8, 5.0, 5.2, 5.4]),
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

    output = figures.fig_fold_spread(
        rows,
        False,
        ["LightGBM-Tweedie (direct)", "Other model"],
    )
    figure = plt.gcf()
    axis = figure.axes[0]
    figure.canvas.draw()

    assert output == tmp_path / "fold_spread.png"
    assert output.is_file()
    assert axis.get_xscale() == "log"
    lower, upper = axis.get_xlim()
    assert lower < 0.7
    assert upper > 5.3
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
    assert axis.get_title(loc="left") == "Direct LightGBM leads on holdout and rolling origins"
    assert "\N{EM DASH}" not in axis.get_title(loc="left")

    original_close(figure)


def test_gbm_vs_baseline_shows_fold_spread_and_holdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = []
    for level in range(1, 13):
        for model, center in [
            ("SeasonalNaive(7)", 0.9),
            ("LightGBM-Tweedie (direct)", 0.6),
        ]:
            rows.extend(
                {
                    "model": model,
                    "fold": f"fold_{fold}",
                    "reconciler": "none",
                    "level": level,
                    "rmsse": center + fold / 100,
                }
                for fold in range(1, 5)
            )
            rows.append(
                {
                    "model": model,
                    "fold": "holdout",
                    "reconciler": "none",
                    "level": level,
                    "rmsse": center,
                }
            )
    monkeypatch.setattr(figures, "OUT", tmp_path)
    original_close, _ = _keep_rendered_figure(monkeypatch)

    output = figures.fig_gbm_vs_baseline(rows, False)
    figure = plt.gcf()
    axis = figure.axes[0]

    assert output == tmp_path / "gbm_vs_baseline_by_level.png"
    errorbars = [
        container for container in axis.containers if isinstance(container, ErrorbarContainer)
    ]
    assert len(errorbars) == 2
    holdout_markers = [
        collection for collection in axis.collections if isinstance(collection, PathCollection)
    ]
    assert len(holdout_markers) >= 2
    assert (
        axis.get_title(loc="left")
        == "LightGBM beats the weekly baseline across rolling-origin means"
    )

    original_close(figure)


def test_reconciliation_per_level_deltas_exclude_invalid_folds_and_models() -> None:
    rows = []
    for level in range(1, 13):
        base = 0.4 + level / 100
        rows.extend(
            [
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "none",
                    "level": level,
                    "rmsse": base,
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "MinT(ols)",
                    "level": level,
                    "rmsse": base + level / 1000,
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "MinT(wls_var)",
                    "level": level,
                    "rmsse": base + 0.005,
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "fold_4",
                    "reconciler": "MinT(ols)",
                    "level": level,
                    "rmsse": 99.0,
                    "origin_weight_status": "NOT RECOMPUTABLE",
                },
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": "MinT(wls_struct)",
                    "level": level,
                    "rmsse": base,
                    "origin_weight_status": "NOT RECOMPUTABLE",
                },
                {
                    "model": "ADIDA",
                    "fold": "holdout",
                    "reconciler": "MinT(ols)",
                    "level": level,
                    "rmsse": 88.0,
                },
            ]
        )

    deltas = figures.reconciliation_per_level_deltas(rows)

    assert sorted(deltas) == ["MinT(ols)", "MinT(wls_var)"]
    assert deltas["MinT(ols)"] == pytest.approx([level / 1000 for level in range(1, 13)])
    assert deltas["MinT(wls_var)"] == pytest.approx([0.005] * 12)


def test_reconciliation_per_level_deltas_average_final_seeds() -> None:
    rows = []
    for seed, base, reconciled in ((1337, 0.5, 0.6), (2027, 0.7, 0.9)):
        for level in range(1, 13):
            common = {
                "model": "LightGBM-Tweedie (direct)",
                "seed": seed,
                "fold": "holdout",
                "level": level,
            }
            rows.append({**common, "reconciler": "none", "rmsse": base})
            rows.append({**common, "reconciler": "MinT(ols)", "rmsse": reconciled})

    deltas = figures.reconciliation_per_level_deltas(rows)

    assert deltas == {"MinT(ols)": pytest.approx([0.15] * 12)}


def test_reconciliation_by_level_uses_finding_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = []
    for level in range(1, 13):
        base = 0.4 + level / 100
        for reconciler, delta in [
            ("none", 0.0),
            ("BottomUp", 0.0),
            ("MinT(ols)", 0.03 if level == 12 else 0.0),
            ("MinT(wls_struct)", 0.0),
            ("MinT(wls_var)", 0.005),
        ]:
            rows.append(
                {
                    "model": "LightGBM-Tweedie (direct)",
                    "fold": "holdout",
                    "reconciler": reconciler,
                    "level": level,
                    "rmsse": base + delta,
                }
            )
    monkeypatch.setattr(figures, "OUT", tmp_path)
    original_close, _ = _keep_rendered_figure(monkeypatch)

    output = figures.fig_reconciliation_by_level(rows, False)
    figure = plt.gcf()
    axis = figure.axes[0]

    assert output == tmp_path / "reconciliation_by_level.png"
    assert output.is_file()
    assert axis.get_title(loc="left") == "MinT(ols) adds its largest holdout error at item by store"
    assert axis.get_ylabel() == "Δ weighted RMSSE vs unreconciled"
    assert "\N{EM DASH}" not in axis.get_title(loc="left")

    original_close(figure)


def test_figure_drift_detects_missing_and_changed_images(tmp_path: Path) -> None:
    committed = tmp_path / "committed"
    rendered = tmp_path / "rendered"
    committed.mkdir()
    rendered.mkdir()
    expected = ("a.png", "b.png")
    for name in expected:
        (committed / name).write_bytes(name.encode())
        (rendered / name).write_bytes(name.encode())

    assert figures.figure_drift(committed, rendered, expected) == []

    (committed / "a.png").unlink()
    missing = figures.figure_drift(committed, rendered, expected)
    assert missing == ["missing committed figure: a.png"]

    (committed / "a.png").write_bytes(b"a.png")
    (committed / "b.png").write_bytes(b"changed")
    stale = figures.figure_drift(committed, rendered, expected)
    assert stale == ["stale committed figure: b.png"]


def test_every_published_figure_is_tracked() -> None:
    assert (
        figures.untracked_published_figures(
            Path(),
            Path("reports/figures"),
            figures.PUBLISHED_FIGURES,
        )
        == []
    )


def test_readme_embeds_every_published_figure_with_boundary_caption() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    for name in figures.PUBLISHED_FIGURES:
        image_index = readme.index(f'src="reports/figures/{name}"')
        caption_start = readme.index("<sub>", image_index)
        caption_end = readme.index("</sub>", caption_start)
        next_image = readme.find("<img ", image_index + 1)
        assert next_image == -1 or caption_end < next_image
        caption = readme[caption_start:caption_end]
        assert "What this does not support:" in caption
