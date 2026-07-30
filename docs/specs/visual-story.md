# Reconciliation visual story delivery spec

Status: APPROVED by the user request; implementation and verification are complete, while local
commit creation is blocked by `.git/index.lock` permissions on 2026-07-29.

## Objective

Finish the public visual story with figures and generated table cells that are fully traceable to
committed measurement artifacts. The result must show what the reconciliation experiment measured,
state what it did not measure, and fail verification when a committed figure is missing or stale.

## Reality audit

- Baseline commit: `f9b13e8`.
- Baseline worktree: clean.
- Baseline gate: `UV_CACHE_DIR=/private/tmp/hf-uv-cache make verify` passed with 201 tests in
  57.70 seconds, plus ruff, format, strict mypy, and table drift checks.
- `README.md` contains no literal `PENDING` or `not measured` table cell at the baseline commit.
- Generated tables still contain unsupported blank cells. Table 1 has unrun model rows, Table 3 has
  base and inapplicable reconciliation blanks, and Table 4 has four blank stage cells.
- The four Table 4 blanks cannot become measured values from committed artifacts:
  - downloader peak RSS was not recorded;
  - per-series inference latency does not apply to download, preparation, or hierarchy construction.
- `reports/metrics.jsonl` contains valid holdout per-level rows for the direct LightGBM base and
  `BottomUp`, `MinT(ols)`, `MinT(wls_struct)`, and `MinT(wls_var)`.
- Valid fold spread does not exist for reconciled per-level accuracy. The legacy `fold_4`
  reconciliation metric rows are marked `NOT RECOMPUTABLE`, and reconciled arrays for the other
  folds were not retained.
- `reports/reconciliation.jsonl` records zero coherence residual for every runnable direct LightGBM
  holdout reconciler. It does not record a base residual before reconciliation.
- The repository does not contain independently forecast aggregate levels. Its base forecast is
  produced at the bottom level and aggregated through `S`, so a figure claiming that independent
  per-level forecasts broke additivity would be unsupported.

## Persona and journey

The primary reader is an AI or ML hiring reviewer. The reader should be able to:

1. identify the winning base model and its fold spread;
2. see that applicable reconciliation methods produced coherent outputs;
3. see the holdout accuracy cost by hierarchy level;
4. understand that fold uncertainty and a pre-reconciliation residual were not retained;
5. regenerate every figure and verify that committed images match their source artifacts.

## Requirements and invariants

- APPROVED: use only `reports/metrics.jsonl`, `reports/reconciliation.jsonl`, and
  `reports/compute.jsonl` as numeric figure and generated-table inputs.
- APPROVED: do not retrain a model, download M5 data, or use ignored `runs/` artifacts.
- APPROVED: preserve the current results. No threshold, assertion, gate, or artifact row may be
  weakened or changed to create a more favorable story.
- APPROVED: every embedded figure caption must state what the figure shows and what it does not
  support.
- APPROVED: missing quantities must say `not measured` with the missing evidence, or `not
  applicable` with the reason. A missing quantity must never render as zero.
- APPROVED: figure titles must state findings.
- APPROVED: the per-level reconciliation comparison is holdout-only. It must not show invented
  confidence intervals or legacy fold values.
- APPROVED: a committed figure check must fail for a missing image or byte drift from a fresh render.
- APPROVED: all Python commands use `uv`.
- APPROVED: all changed prose, source, tests, titles, labels, and captions contain no U+2014.

## Non-goals

- No new model or reconciler run.
- No fold-spread claim for reconciled accuracy.
- No claim that independently produced aggregate forecasts were incoherent.
- No neural, AutoETS, reduced hierarchy, or `MinT(shrink)` implementation.
- No change to M5 metric rows or compute measurements.
- No network access or external publication.

## Acceptance criteria

1. Every generated missing cell in README Tables 1, 3, and 4 is explicit about whether it is not
   measured or not applicable, with a reason.
2. Existing figures use finding-led titles.
3. `gbm_vs_baseline_by_level.png` is embedded with an honest caption.
4. A new per-level reconciliation figure is generated from valid direct LightGBM holdout rows.
5. The reconciliation summary figure shows the recorded zero residual beside each applicable
   method without implying a measured base residual.
6. Every figure caption includes a `What this does not support:` clause.
7. `make figures` regenerates every committed figure.
8. `make figures-check` fails when a figure is missing or differs from a fresh render.
9. `make verify` includes the figure check.
10. Focused tests and the full gate pass, and rendered images are visually inspected.
11. README, `reports/RESULTS.md`, and `docs/PROGRESS.md` agree with the committed evidence boundary.

## Dependency-wave tasks

### VIZ-1: Generated missing-cell contract

- Status: verified.
- Dependencies and consumers: `reports/*.jsonl` feed `scripts/check_results_table.py`; README and
  `reports/RESULTS.md` consume the generated Markdown.
- Wave and lane: wave 1, reporting contract.
- File and data ownership: `scripts/check_results_table.py`,
  `tests/scripts/test_check_results_table.py`, generated Markdown regions.
- User-visible acceptance: no unsupported generated measurement cell is blank.
- Safety invariant: a missing metric is never rendered as zero.
- RED command: `UV_CACHE_DIR=/private/tmp/hf-uv-cache uv run pytest -q
  tests/scripts/test_check_results_table.py`.
- Expected RED: new explicit-cell assertions fail against the current renderer.
- GREEN command: the same focused command with all named tests passing.
- Integration: `scripts/check_results_table.py --render` followed by `--check`.
- QA evidence: generated README Tables 1, 3, and 4.
- Side effects: local generated Markdown edits only.
- Recovery: revert the renderer and regenerate the prior tables.
- Parallel-safe-with: none, because the next wave consumes the reporting language.

### VIZ-2: Reconciliation figures and caption contract

- Status: verified.
- Dependencies and consumers: VIZ-1 wording; committed metric and reconciliation JSONL; README.
- Wave and lane: wave 2, visual evidence.
- File and data ownership: `scripts/capture_screenshots.py`,
  `tests/scripts/test_capture_screenshots.py`, `reports/figures/*.png`, README prose.
- User-visible acceptance: the holdout per-level cost and recorded coherence result are visible,
  with the unavailable fold spread stated.
- Safety invariant: rows marked `NOT RECOMPUTABLE` are excluded from the accuracy figure.
- RED command: `UV_CACHE_DIR=/private/tmp/hf-uv-cache uv run pytest -q
  tests/scripts/test_capture_screenshots.py`.
- Expected RED: new figure and source-filter assertions fail before implementation.
- GREEN command: the focused figure and caption assertions pass against the measured artifacts.
- Integration: `UV_CACHE_DIR=/private/tmp/hf-uv-cache make figures`.
- QA evidence: all PNG files under `reports/figures/`, inspected at original resolution.
- Side effects: deterministic local PNG regeneration.
- Recovery: regenerate from the previous script revision.
- Parallel-safe-with: none, due to shared generator and test files.

### VIZ-3: Missing and stale figure gate

- Status: verified.
- Dependencies and consumers: VIZ-2 establishes the complete published figure set; Make and CI
  consume the check.
- Wave and lane: wave 3, verification.
- File and data ownership: figure generator, figure tests, Makefile.
- User-visible acceptance: stale or missing committed images fail locally before handoff.
- Safety invariant: the check renders from source artifacts and compares bytes; it does not accept
  timestamps as evidence of freshness.
- RED command: `UV_CACHE_DIR=/private/tmp/hf-uv-cache uv run pytest -q
  tests/scripts/test_capture_screenshots.py`.
- Expected RED: missing helper or check behavior fails.
- GREEN command: the same focused command with all named tests passing after the new PNG is staged.
- Integration: `UV_CACHE_DIR=/private/tmp/hf-uv-cache make figures-check`.
- QA evidence: a temporary tampered image causes a focused test failure.
- Side effects: temporary render directory only during checks.
- Recovery: remove the Make target and check option; committed figures remain intact.
- Parallel-safe-with: none, due to the shared generator.

### VIZ-4: Reality sync and handoff

- Status: implementation and verification are complete; local commit creation is blocked by
  `.git/index.lock` permissions.
- Dependencies and consumers: VIZ-1 through VIZ-3.
- Wave and lane: wave 4, integration.
- File and data ownership: README, `reports/RESULTS.md`, `docs/PROGRESS.md`, local Git history.
- User-visible acceptance: one coherent narrative, verified commands, limitations, and local
  commits with Armando Gonzalez as author.
- Safety invariant: no push, PR, tag, release, dataset, run artifact, or oversized file.
- RED command: not applicable; this wave consumes prior RED and GREEN evidence.
- GREEN command: `UV_CACHE_DIR=/private/tmp/hf-uv-cache MPLCONFIGDIR=/private/tmp/hf-mpl-cache
  make verify`.
- Integration: Git diff review, text guard, file-size guard, and author inspection.
- QA evidence: final PNG inspection plus the full gate output.
- Side effects: scoped local commits only.
- Recovery: ordinary local Git reverts after owner review.
- Parallel-safe-with: none, because this is the integration wave.

## Assumptions and user-gated decisions

- IMPLEMENTED assumption: the user asked for autonomous completion and local commits, so no
  intermediate approval is required.
- No user-gated decision remains.
- If the committed evidence cannot support a proposed plot, the plot is omitted and the limitation
  is published.
