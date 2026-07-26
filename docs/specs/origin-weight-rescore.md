# Origin-correct rolling-fold rescore

**Status:** VERIFIED locally on 2026-07-25; Git commit blocked by read-only `.git`.

## Objective and user journey

Recompute every saved base-model forecast with the dollar-sales weights available at
that forecast's own training origin, without fitting a model or running reconciliation.
An operator runs one argparse entrypoint per workflow config, inspects an old-versus-new
table, then runs the publisher to regenerate the dataset-matched report without losing
reconciliation evidence.

## Reality audit

- `hierarchy.weights.weights_for_cutoff()` and
  `backtest.scoring.build_context()` already enforce a fold-local weight window.
- Production grep shows weights reach forecasting results only through
  `metrics/wrmsse.py`; models, features, and reconciliation algorithms do not read
  them.
- Saved `base_*.npy` artifacts exist for all 55 published full-M5 base-model/fold
  headlines: 11 models across four rolling folds plus holdout.
- The historical engine scored float64 model output before saving float32 arrays. The
  saved evidence therefore cannot reconstruct unavailable pre-save last bits exactly;
  the unchanged recursive-LightGBM holdout exposed a 1e-9 difference. Corrected rows
  are exact scores of the saved float32 evidence, and future engine runs now score the
  bits they save.
- `reports/metrics.jsonl` currently contains 660 base rows and 408 reconciliation rows.
  Neither set records weight-window provenance.
- `scripts/publish_metrics.py` starts from an empty metric list, so it drops the 408
  reconciliation rows, and the shared merge key omits `dataset`.
- Coverage text is passed into `metric_rows()` as a caller-supplied string and can
  contradict the row's own counts.

Audit command:

```bash
rg -n "weights|weights_for_cutoff|CutoffWeightVector" --glob '*.py'
find runs -maxdepth 3 -type f -name 'base_*.npy' -print
wc -l reports/*.jsonl runs/run_*/metrics.jsonl
```

## Requirements and invariants

1. `scripts/rescore_origin_weights.py` accepts `--config` and repeatable `--run`.
   With no explicit runs, it selects every run with `metrics.jsonl` whose recorded
   dataset matches the workflow.
2. The hierarchy and one scoring context are built once per fold, then reused for
   every saved forecast across every selected run.
3. Every selected `base_*.npy` is either scored or raises an exception that names the
   path and reason. A published base row with no saved forecast is also an error.
4. Corrected deterministic rows use `backtest.engine.metric_rows()` so keys and
   rounding cannot drift. They retain model device and original forecast Git SHA
   provenance from the run's existing rows.
5. Original run-local `metrics.jsonl` remains unchanged.
   `metrics_origin_weights.jsonl` is replaced only after a complete successful rescore.
6. The publisher prefers corrected run-local rows when present, keys metric and compute
   rows by dataset, preserves every existing reconciliation row, and refuses a
   reconciliation-key loss.
7. Coverage is computed from `n_series`, `n_series_excluded`,
   `weight_covered`, and the scoring result's total series count. Callers cannot
   inject a label.
8. Full, sample, and synthetic report variants are republished from their matching
   corrected runs. Legacy reconciliation rows remain numerically unchanged because
   no saved reconciled arrays exist and running `05_reconcile.py` is out of scope.
9. No LightGBM training, other model fitting, Docker, or reconciliation execution.
10. `metrics/wrmsse.py` and `metrics/scaling.py` remain unchanged.

## Acceptance criteria

- Focused tests capture RED before implementation and pass after it.
- Each corrected base row has `weight_window_start` and `weight_window_end` matching
  its `train_end`.
- The full-M5 published report retains all reconciliation keys it had before
  publication.
- Every published coverage value equals the derived label for that row.
- The final handoff reports every changed full-M5 base headline, four-fold model
  means, ranking impact, and every non-recomputable row with its artifact-based reason.
- `pytest`, `ruff check`, `ruff format --check`, and configured strict mypy are run and
  their unedited terminal summaries are reported.

## Dependency waves

| ID | Outcome | Status | Wave | Files / data |
|---|---|---|---|---|
| OW-1 | Lock metric-row, coverage, and publication contracts with RED tests | verified | 1 | `tests/backtest/`, `tests/scripts/` |
| OW-2 | Implement shared row contract, rescorer, and lossless publisher | verified | 2 | `backtest/engine.py`, `reconciliation/run.py`, `scripts/` |
| OW-3 | Rescore and republish full/sample/synthetic evidence | verified | 3 | ignored `runs/`, committed `reports/` |
| OW-4 | Review, full gates, truth-sync, and commits | blocked | 4 | tests, `docs/PROGRESS.md`, Git |

## TDD, verification, and recovery

- RED: focused tests must fail because the new rescorer/publication contract does not
  exist and coverage still accepts a hard-coded value.
- GREEN: rerun those exact focused tests after the smallest implementation.
- Integration: execute the rescorer and publisher for each available workflow, then
  verify provenance, coverage, row-key preservation, and report/result rendering.
- Full gates: `pytest`, `ruff check .`, `ruff format --check .`, and the repository's
  configured strict mypy command.
- Manual QA: inspect the printed comparison tables and independently derive the final
  changed-row and mean tables from pre-rescore and corrected JSONL.
- Recovery: delete `metrics_origin_weights.jsonl` to discard ignored run-local output;
  restore committed report files from the pre-task Git commit if the regenerated
  evidence fails verification. Original forecast arrays and original run-local
  metrics are never modified.

## Verified deviations and blockers

- Exact pre-save float64 forecasts do not exist. Retraining is forbidden, so the
  saved float32 artifact score is the only recomputable score; the CLI emits an
  explicit NOT RECOMPUTABLE precision warning when an unchanged holdout differs.
- No reconciled forecast arrays exist. All 408 preserved full-M5 reconciliation
  level rows are labeled NOT RECOMPUTABLE and hidden from human-facing numeric tables.
- The managed filesystem rejects `.git/index.lock`, so the locally verified changes
  cannot be staged or committed in this session.
