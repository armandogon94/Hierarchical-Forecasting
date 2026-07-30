# Project status

What is built, what is not built, and what has not been verified. The README states the
findings; this file states the boundaries around them.

Every number here comes from `reports/metrics.jsonl` and `reports/compute.jsonl` on the full
M5 panel (`cfg/workflow_m5_full.yaml`, `DATASET: m5-full`), seed `1337`, CPU, on Apple Silicon
(4P+6E cores, 32 GB), CPython 3.12.13.

---

## 0. Current delivery: reconciliation visual story

Status on 2026-07-29: implementation and artifact verification are complete; local commit creation
is blocked by the workspace permission profile.

**Baseline.** Commit `f9b13e8`, clean worktree. The before gate
`UV_CACHE_DIR=/private/tmp/hf-uv-cache make verify` passed ruff, format, strict mypy, 201 tests in
57.70 seconds, and generated-table drift.

**VIZ-1, generated missing-cell contract: verified.** The focused RED run failed 3 new tests because
unrun model rows, four compute-stage cells, and base or failed reconciliation cells were blank.
After the renderer change, 10 focused tests passed. Generated cells now say `not measured` with the
missing artifact, or `not applicable` with the reason.

**VIZ-2, reconciliation figures: verified.** The focused RED run failed 5 figure contract tests.
The GREEN run passed after adding the per-level holdout comparison, recorded coherence residuals,
finding-led titles, source-status filtering, and limitation captions. Five figures regenerate from
the committed full-panel JSONL artifacts. The new plot excludes every row marked
`NOT RECOMPUTABLE`. The two base-model level charts now show measured rolling-origin spread; the
reconciliation level chart remains holdout-only because reconciled fold arrays were not retained.

**VIZ-3, missing and stale figure gate: implemented and correctly blocking.** A fresh render first
reported all four old PNGs stale and the new PNG missing. After regeneration, all five files matched
byte for byte. Independent review then found that the new ignored PNG was not in the Git index, so
the gate now also checks trackedness. `.gitignore` explicitly allowlists the five published figures.

**After gate before the trackedness review:** `UV_CACHE_DIR=/private/tmp/hf-uv-cache
MPLCONFIGDIR=/private/tmp/hf-mpl-cache make verify` passed ruff, format, strict mypy, 208 tests in
46.97 seconds, generated tables, and five fresh-render comparisons.

**Current after gate:** after path-scoped staging of the two new paths, the full command passes
ruff, formatting, strict mypy, 211 tests in 44.55 seconds, generated-table drift, and five
fresh-render comparisons. The README tree check also passes.

**BLOCKED:** local commit creation fails with `fatal: Unable to create '.git/index.lock':
Operation not permitted`. The two new files are staged, but this workspace cannot complete the
requested commit. No project file can repair that permission.

**NEXT ACTION:** in a Git-writable session, path-scope the remaining reviewed files and create the
requested local commits with Armando Gonzalez as author. Then rerun:

```bash
UV_CACHE_DIR=/private/tmp/hf-uv-cache MPLCONFIGDIR=/private/tmp/hf-mpl-cache make verify
UV_CACHE_DIR=/private/tmp/hf-uv-cache uv run python scripts/check_tree.py --check
```

Inspect author metadata and do not push.

The authoritative task contract and RED or GREEN commands are in
[`docs/specs/visual-story.md`](specs/visual-story.md).

---

## 1. Implemented

**Data acquisition and preparation.** `scripts/download_data.py` fetches the ungated Nixtla
mirror with a hard SHA-256 assert, three bounded retries and an idempotent skip, and raises
named exceptions (`ChecksumMismatchError`, `DownloadFailedError`, `ArchiveLayoutError`).
`datasets/prepare.py` unpivots the wide sales matrix in DuckDB into a 59,181,090-row Parquet
panel, with the holdout actuals written to a physically separate file.

**The hierarchy and the metric.** The 12 levels are declared as data in `cfg/hierarchy_m5.yaml`
and validated by Pydantic. `S` is a sparse 42,840 x 30,490 CSR with exactly 365,880 non-zeros.
All 42,840 official dollar-sales weights are recomputed and agree with Walmart's published
`weights_evaluation.csv` to `max abs diff 5.0e-13`. Two negative controls guard that gate: the
wrong file (`weights_validation.csv`) and the wrong window (`d_1886..d_1913`) both fail it.
The RMSSE denominator is masked to each series' post-launch window, and a test proves that
removing the mask changes the answer by 10.89x on a synthetic series with 365 leading zeros.

**Backtest harness.** Four rolling origins plus the leaderboard-comparable holdout.
`datasets/folds.py` is index math only and a test greps it to prove it imports no data library.
`backtest/engine.py` is restartable per fold and writes one JSONL row per
(model, reconciler, fold, level). `backtest/leakage.py` injects a sentinel and is used both as
a test and as a live assertion.

**Models.** `AllZeros`, `Naive`, `SeasonalNaive(7)`; the intermittent-demand family
(CrostonClassic, CrostonSBA, CrostonOptimized, ADIDA, IMAPA, TSB) as `statsforecast` adapters;
and a global LightGBM with `objective="tweedie"` in both direct and recursive multi-step
variants. Zero hyperparameters live in Python.

**Reconciliation.** `BottomUp`, `MinT(ols)`, `MinT(wls_struct)` and `MinT(wls_var)` through the
sparse `hierarchicalforecast` variants, plus an independent 30-line `BottomUp` oracle that
agrees with the library to `0.0` exactly. `reconciliation/coherence.py` asserts
`||S y_bottom - y_agg||inf < 1e-6` at runtime for every model x method, not only in tests.
`TopDown` and `MiddleOut` refusals are published with the library's exact message.

**Evaluation weights are origin-local.** `weights_for_cutoff()` computes the weight vector for
the configured trailing window at an arbitrary origin. Every metric and reconciliation row
records `weight_window_start` / `weight_window_end`, and `build_context()` raises
`WeightWindowMismatchError` before reading panels if the recorded window is not exactly the
configured trailing window ending at that fold's `train_end`. The official `d_1941` parity gate
is unchanged and primes the cache with the verified vector.

**Reports and gates.** `scripts/publish_metrics.py` and `scripts/check_results_table.py`
regenerate every published table from `reports/metrics.jsonl`; `--check` exits non-zero on any
diff, and the renderer mechanically refuses any row whose `dataset` is not `m5-full`.
`scripts/check_tree.py` regenerates the README repository tree from `git ls-files`. Thirteen
ADRs are in `docs/adr/`. Six Mermaid diagram sources are in `docs/diagrams/`. Five published
figures regenerate through `make figures`; `make figures-check` compares a fresh render byte for
byte and rejects missing, stale, or untracked published images.

**Offline fixture.** `data/synthetic/` is generated by `scripts/make_synthetic_retail.py` at
seed 1337, contains no M5 rows, and is freely redistributable. It is what CI, the quickstart
and `scripts/verify_fresh_clone.sh` run against. Its metrics are labelled `synthetic` and the
renderer refuses them.

---

## 2. Not implemented

- **The neural stage.** `models/deep.py`, a `04_train_deep.py` entrypoint and a device
  benchmark do not exist. `models/registry.load_all_models()` already tolerates the absent
  module, and `set_seed(..., include_torch=True)` exists for whoever picks it up. That stage
  must run in its own process: see ADR 0012. Every unmeasured N-HiTS cell carries that reason,
  never a guess.
- **The zero-shot foundation-model stage.** `models/foundation.py`, a `07_zeroshot.py`
  entrypoint and `metrics/pinball.py` do not exist. The optional dependency is declared under
  `[project.optional-dependencies] foundation` and is not installed by default.
- **The leakage tripwire is configured but not wired.** `SUSPICIOUS_WRMSSE_BELOW: 0.52` is read
  from config and documented, but nothing enforces it: there is no evaluate entrypoint that
  refuses to write a suspiciously good row and no `--i-have-audited-this` override. The best
  measured score (0.6519) is comfortably above the threshold, so it would not have fired, but
  that is luck rather than a control. This is the most important gap in the repository.
- **`AutoETS`.** No full-panel metric artifact exists. The stage was skipped after a timing probe
  exceeded the stage budget, so every unmeasured cell carries that evidence boundary and no
  extrapolated full-panel runtime is published. Restricting it to levels 1 to 9 would need direct
  aggregate-level forecasting, which this bottom-up architecture does not support.
- **The reduced 84-series fallback hierarchy for `MinT(shrink)`.** `RECONCILIATION.REDUCED_LEVELS`
  is configured; no code path builds the reduced `S`.
- **Price rank within department.** `features/prices.py` ships price level, price momentum and
  weeks-since-change. The within-department daily rank over the 47.7 M-row price table costs
  more than the feature is worth at this budget.
- **No hyperparameter search.** `_params()` cross-products a dict-of-lists at runtime, but only
  one point per parameter is configured in `cfg/hp_*.json`.
- **No test for engine restart.** The engine is restartable through per-fold `done.json`
  markers and the behaviour was checked by hand, but no automated test proves that
  resume-from-fold-2 equals a straight-through run.
- **No reconciliation parity or coherence regression test.**
  `tests/reconciliation/test_methods.py`, `test_run_behavior.py` and `test_weight_provenance.py`
  cover dispatch, guards, the stage runner and weight provenance. The `BottomUp`-versus-library
  parity check and the coherence residual are still script-only.

---

## 3. Known gaps in the published results

Ranked by how much they should worry a reader.

1. **The reconciliation table covers `fold_4` and the holdout only**, and 5 of the 11 base
   models. Running 11 models x 5 folds x 7 methods did not fit the compute budget. Every row
   present is real; the table is narrower than planned.
2. **Reconciliation WRMSSE for folds other than the Table 3 base model is marked NOT
   RECOMPUTABLE.** Base forecasts were saved as float32 arrays and could be rescored with
   origin-local weights; reconciled forecasts were not saved, so 408 legacy reconciliation
   level rows are retained for audit and are not rendered as corrected results. Structural
   coherence and refusal evidence remains valid because it does not consume evaluation weights.
3. **`MinT(shrink)` fails on a library shape error, not on memory.** The published note carries
   `ValueError: all the input arrays must have same number of dimensions...` after about 9.0
   minutes. Whether that is a `hierarchicalforecast` bug, a wrong argument shape here, or a
   consequence of the 28-column residual sample was not determined. ADR 0005 records the
   full-hierarchy shrinkage estimate as **unmeasured**, which is accurate, but the reason is
   less well characterised than it should be.
4. **Reconciliation residuals come from a 28-column window**, the preceding fold's
   out-of-sample errors. That is thin for a variance estimate. Concatenating several preceding
   folds is the obvious next step.
5. **The all-zeros WRMSSE (5.3907) is high.** RMSSE for an all-zeros forecast is
   `sqrt(mean(y^2)/scale)`, so 5.39 is plausible when a series' mean squared level greatly
   exceeds its mean squared difference, and it is consistent across all five splits
   (5.3152 ± 0.0888). The expected value was not derived independently.
6. **`peak_rss_gb` is process-wide**, so the baseline models appear to use 5.5 GB. That is the
   scoring context the engine already holds, not the model's own footprint. The table caption
   says so, but the column still misleads at a glance.
7. **Coverage is reported, not gated.** `--cov-fail-under=80` is not in the CI test step,
   because the tests needing the full M5 panel skip on the runner and drag measured coverage
   below the threshold for reasons unrelated to test quality. `fail_under = 80` remains in
   `[tool.coverage.report]`.
8. **The holdout is the M5 private-leaderboard window**, which the community has collectively
   seen. The score is comparable to that leaderboard but is not an out-of-time result relative
   to the literature.
9. **Diagram geometry is gated but has never returned a PASS on this machine.**
   `scripts/check_diagram_text.py` and `make diagrams-check` are wired into the docs-drift
   workflow. On the development machine Mermaid CLI cannot initialise Chromium, so no
   rendered geometry PASS is claimed and no SVG export is committed. The 22 diagram sources
   were audited to carry the required top-level `htmlLabels: false` directive.
10. **Figure byte drift is a local reproducibility gate.** PNG bytes can vary with fonts or
    Matplotlib builds across operating systems. The check is intentionally kept out of the
    cross-platform workflow until rendering runs in one canonical environment.

---

## 4. Verification status

| Check | Status |
|---|---|
| `ruff check .` | PASS, zero errors, zero undocumented suppressions |
| `ruff format --check .` | PASS, 108 files |
| `mypy --strict hierarchy metrics reconciliation models/protocols.py` | PASS, 15 files |
| `pytest -q --cov` | PASS, 201 passed in 260.6 s, measured coverage 82.58% |
| Weight parity, 42,840 rows | PASS, `max abs diff 5.000e-13` |
| Leakage sentinel, all 5 cutoffs | PASS, all 30 feature columns bit-identical |
| `metrics.jsonl` byte-identical across two cold runs | PASS (`diff -q`, no output) |
| `scripts/check_results_table.py --check` | PASS |
| Anti-fabrication negative control | PASS, an edited table digit fails the check |
| Renderer refusal of fixture rows | PASS, synthetic rows and both bypass flags rejected |
| `scripts/check_tree.py --check` | PASS, README tree matches `git ls-files` |
| `tests/test_repo_text.py` em dash guard | PASS, verified by injecting one and watching it fail |
| `bash scripts/verify_fresh_clone.sh` | PASS, "fresh clone reproduces the documented quickstart": `uv sync --locked`, `make all-synthetic`, artifact checks, AllZeros-is-worst calibration, synthetic weight parity, renderer refusal, empty `data/sample` index, no tracked scaffolding, then 133 passed and 31 skipped in 465.0 s. The 31 skips need the local M5 download and each states that reason |
| `docker build` plus the container synthetic run | PASS from a throwaway clone of committed HEAD: build succeeds and `docker run --rm -e FORECAST_ACCELERATOR=cpu <image> make all-synthetic` exits 0 through all four stages, with synthetic WRMSSE matching the host-side run to four decimals |
| Model protocol conformance | PASS, 43 passed; both LightGBM rows are really fitted against the synthetic fixture, so the determinism test covers all 13 registered models |
| Conformance without the ignored fixture artifacts | PASS, 43 passed with `data/synthetic/weights.parquet` and `summing_matrix.npz` moved away, confirming the suite depends only on the seven committed fixture files |
| Diagram source directives | PASS, 22 of 22 carry the required top-level init |
| `scripts/check_diagram_text.py` geometry render | NOT RUN, Chromium initialisation fails on the development machine, so no geometry PASS is claimed |
| `make diagrams` SVG export | NOT RUN, same Chromium failure, so no SVG is committed |
| GitHub Actions | NOT RUN. Both workflows are committed and every command in them was run locally, but the matrix `{ubuntu, macos-14, windows} x {3.12, 3.13}` has never executed. Windows is the least tested; `sys.path` handling is the likeliest thing to break there |

---

## 5. Measured numbers and the config that produced them

**Data (stage 00: 17.9 s wall, 1.70 GB peak RSS)**
`rows 59,181,090 · total_units 66,927,173 · zero_rate 0.6800 · 30,490 series · d_1..d_1941`
`prices_daily 47,735,397 rows · holdout_long 853,720 rows (d_1942..d_1969, zero_rate 0.5527)`
`13,435 of 30,490 series (44.1%) sold nothing in their first 365 days`

**Hierarchy (stage 01: 6.6 s wall, 5.76 GB peak RSS, `--verify-aggregation`)**
`cardinalities [1,3,10,3,7,9,21,30,70,3049,9147,30490] = 42,840`
`S: 42,840 x 30,490 CSR, nnz 365,880, data 1,463,520 B`
`weight parity max abs diff 5.000e-13 · dollar parity 7.78e-08 · every level sums to 1.000000000`
`weight window d_1914..d_1941, total dollar sales 3,900,976.02`
`aggregation round-trip exact: True`

**WRMSSE (holdout `d_1942..d_1969` and the 4-fold rolling-origin mean)**

| Model | holdout | 4-fold |
|---|---|---|
| LightGBM-Tweedie (direct) | **0.6519** | 0.6531 ± 0.0694 |
| SeasonalNaive(7) | 0.8470 | 0.9256 ± 0.0673 |
| ADIDA | 0.9485 | 1.0873 ± 0.0305 |
| IMAPA | 0.9544 | 1.0879 ± 0.0323 |
| CrostonClassic | 0.9555 | 1.0842 ± 0.0327 |
| CrostonSBA | 0.9586 | 1.0965 ± 0.0331 |
| TSB | 0.9969 | 1.0984 ± 0.0346 |
| CrostonOptimized | 1.0013 | 1.1164 ± 0.0597 |
| LightGBM-Tweedie (recursive) | 1.2578 | 1.2364 ± 0.1899 |
| Naive | 1.7520 | 1.5869 ± 0.1294 |
| AllZeros | 5.3907 | 5.3152 ± 0.0888 |

The LightGBM configuration that produced 0.6519 is `cfg/hp_lightgbm.json`:
`objective=tweedie, tweedie_variance_power=1.1, learning_rate=0.05, num_leaves=64,
min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.1,
num_boost_round=300, max_bin=128, num_threads=10`, on a 6,829,760 x 30 float32 design matrix
from `FEATURES.N_ORIGINS=8`, `ORIGIN_STRIDE=28`. Fit 59.0 to 102.1 s per fold, peak RSS 4.1 GB.

Classical family fit time over the full 30,490 series: 7.8 to 18.8 s per fold per method. A
1,000-series probe over-estimated this by roughly 7x, because per-series overhead amortises
much better at scale. Do not size a stage from a small probe.

**Weight drift by fold**, L1 distance between the origin-local weight vector and the verified
`d_1941` vector:

| Fold | local window | L1 distance |
|---|---|---:|
| `fold_1` | `d_1802..d_1829` | 1.4058 |
| `fold_2` | `d_1830..d_1857` | 1.3818 |
| `fold_3` | `d_1858..d_1885` | 1.1106 |
| `fold_4` | `d_1886..d_1913` | 0.8585 |
| `holdout` | `d_1914..d_1941` | 0.0000 |

That drift is why every saved base forecast is scored at its own origin. Rescoring 70 saved
float32 arrays across `run_0`, `run_1`, `run_2` and `run_4` moved the 4-fold means by between
-0.0112 and +0.0153 and **changed the ranking**: `CrostonClassic` moved ahead of `ADIDA` and
`IMAPA`, and `CrostonSBA` ahead of `TSB`. Saved float32 arrays are the scoring evidence; the
pre-save float64 bits are not retained, so they are not an alternative source of truth.

**Independent `BottomUp` oracle versus `hierarchicalforecast.BottomUpSparse`:**
`max abs diff 0.0` on a 91-series fixture, and `own_bu_delta` logged as `0.0` for every model
on the full panel.

**Synthetic fixture (`cfg/workflow_synthetic.yaml`, seed 1337)**
Generator-owned files total 163,047 bytes; measured zero rate 0.6318; 200 bottom series, 434
total series, 800 days (772 train + 28 holdout). Weight parity passed over 434 rows with
`max abs diff 1.110e-16`. `AllZeros` was worst on every split.

**Environment:** duckdb 1.5.5 · polars 1.43.0 · numpy 2.5.1 · scipy 1.18.0 ·
statsforecast 2.1.1 · hierarchicalforecast 1.5.1 · neuralforecast 3.2.0 · lightgbm 4.7.0 ·
torch 2.13.0 · CPython 3.12.13.

---

## 6. Debugging note worth carrying forward

The GBM stage once exited **139 (SIGSEGV)** with no traceback. Cause: torch imported before
LightGBM trains, which puts two `libomp` runtimes in one process. The minimal reproduction and
the structural fix are in **ADR 0012**. If a stage dies with no traceback, check what else is
in `sys.modules` before assuming an out-of-memory kill.
