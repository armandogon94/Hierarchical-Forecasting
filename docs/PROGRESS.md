# Project status

What is built, what is not built, and what has not been verified. The README states the
findings; this file states the boundaries around them.

Every current bakeoff number here comes from
`reports/architecture_bakeoff_leaderboard.json`, whose generator reads the full-panel
measurement archive, compute rows, reconciliation rows, and Optuna export. Historical project
numbers below come from `reports/metrics.jsonl` and `reports/compute.jsonl`. All use
`cfg/workflow_m5_full.yaml`, `DATASET: m5-full`, CPU on Apple Silicon, and CPython 3.12.13.

---

## 0. Current delivery: temporal architecture bakeoff

Status on 2026-07-30: complete and verified locally. No Git write command was run; all changes
remain for owner review.

The authoritative contract is `docs/SPEC.md`. It was created in this delivery because no prior
`docs/SPEC.md` existed. The fixed outer folds, holdout, WRMSSE implementation, hierarchy, and
reconciliation algorithms are unchanged.

**BAKE-1, registry and tracking: complete.** `cfg/model_registry.yaml` defines DLinear, N-HiTS,
PatchTST, and MambaSSM. MLflow writes to the ignored local `mlruns/` file store. Optuna writes to
the ignored resumable `optuna.db`. Every search seed and final fold is tracked with resolved
configuration, device, library versions, wall time, parameter count, and peak RSS.

**BAKE-2, shared adapters and process isolation: complete.** NeuralForecast 3.2.0 provides DLinear,
N-HiTS, and PatchTST. MambaSSM uses mambapy 1.2.0 through one custom NeuralForecast adapter. It is a
pure-PyTorch reimplementation, not the authors' `mamba_ssm` CUDA kernel. Each model, seed, and fold
runs in a fresh process. The measured sandbox device is CPU because MPS is unavailable.

**BAKE-3, search: complete.** Optuna completed 32 configurations, eight per deep model, with two
fixed seeds per configuration. `reports/deep_search_leaderboard.json` records every completed
configuration, both seed scores, uncertainty, Optuna importance, parameter count, time, RSS, and
the full best parameters. Two failed Mamba trial attempts remain visible: one stale interrupted
trial and one measured memory-floor refusal.

**BAKE-4, final bakeoff: complete.** SeasonalNaive, LightGBM direct, DLinear, N-HiTS, PatchTST,
and MambaSSM completed three seeds, five evaluation windows, all 12 hierarchy levels, and the
existing reconciliation protocol. The archive contains 1,080 base metric rows. The runner
enforced at least 25 percent system memory free, trained one model at a time, and checkpointed
reconciliation after every fold.

**BAKE-5, generated publication: complete.** A dedicated architecture measurement JSONL keeps
raw evidence separate from the compact 98,807-byte summary. The exporter generates JSON and CSV
leaderboards, three finding-led figures, and marked sections in README and `reports/RESULTS.md`.
The docs workflow reruns both renderers and fails on drift.

**Measured answer:** LightGBM direct ranks first at 0.657309 rolling WRMSSE, with temporal fold
standard deviation 0.068625 and seed standard deviation 0.003691. SeasonalNaive ranks second at
0.925621. DLinear is the best deep entrant at 0.996494. No deep model beats LightGBM at any
hierarchy level beyond the preregistered combined fold-spread threshold. BottomUp, MinT OLS, and
MinT structural WLS all preserve the complete model ranking.

**Compute reading:** LightGBM has 19,200 counted leaf values, mean fit time 36.471 seconds per
fold, and maximum process RSS 4.990 GB. DLinear has 4,760 parameters, mean fit time 2.004 seconds,
and maximum process RSS 4.936 GB. MambaSSM has 3,148 parameters, mean fit time 21.737 seconds,
and maximum process RSS 4.941 GB. These are process-wide RSS measurements, not isolated model
allocations.

**Search reading:** 32 configurations completed, eight per deep model and two seeds per
configuration. DLinear's winner-runner gap is 0.038585 versus combined seed noise 0.038206.
MambaSSM's gap is 0.199909 versus 0.108618. N-HiTS and PatchTST are not separated from their
runner-up beyond seed noise.

**RED and GREEN evidence:**

- Registry and tracking: 12 focused failures before implementation, then 12 passes.
- Deep adapters: 3 focused failures before implementation, then 3 passes.
- Instrumentation: 5 focused failures before implementation, then passes.
- Memory guard: import failure before implementation, then passes.
- Search: 4 focused failures before implementation, then passes.
- Orchestrator: 3 focused failures before implementation, then passes.
- Publication exporter: module import failure before implementation, then 3 passes.
- Measurement archive: module import failure before implementation, then 1 pass.
- Reconciliation and publication focus before final runs: 38 passes.
- Final archive and compact-publication regression: 15 passes.

**BLOCKED:** none.

**NEXT ACTION:** owner reviews the working tree and generated figures, then decides whether to
commit the completed slice. Codex must not create that commit.

**Working-tree inventory for owner review**

Modified:

- `.github/workflows/docs-drift.yml`, `.gitignore`, `Makefile`, `README.md`, `pyproject.toml`,
  `uv.lock`
- `backtest/engine.py`, `models/baselines.py`, `models/gbm.py`, `models/protocols.py`,
  `models/registry.py`, `reconciliation/run.py`
- `utils/resources.py`, `utils/run_meta.py`
- `scripts/capture_screenshots.py`, `scripts/check_results_table.py`, `scripts/check_tree.py`
- `tests/reconciliation/test_run_behavior.py`, `tests/scripts/test_capture_screenshots.py`,
  `tests/scripts/test_check_results_table.py`, `tests/utils/test_resources.py`
- `docs/PROGRESS.md`, `docs/ports.example.md`, `reports/RESULTS.md`
- `reports/compute.jsonl`, `reports/metrics.jsonl`, `reports/reconciliation.jsonl`
- `reports/figures/fold_spread.png`, `reports/figures/gbm_vs_baseline_by_level.png`,
  `reports/figures/reconciliation_by_level.png`, `reports/figures/reconciliation_delta.png`,
  `reports/figures/results_by_level.png`

Created:

- `04_train_deep.py`
- `cfg/deep_best.json`, `cfg/model_registry.py`, `cfg/model_registry.yaml`
- `docs/SPEC.md`, `docs/adr/0015-registry-tracking-and-process-isolation-for-deep-bakeoff.md`,
  `docs/bakeoff-status.html`
- `models/deep.py`, `utils/tracking.py`
- `scripts/archive_architecture_measurements.py`, `scripts/export_architecture_bakeoff.py`,
  `scripts/run_architecture_bakeoff.py`, `scripts/run_deep_search.py`
- `reports/architecture_bakeoff_leaderboard.csv`,
  `reports/architecture_bakeoff_leaderboard.json`,
  `reports/architecture_bakeoff_measurements.jsonl`, `reports/deep_search_leaderboard.json`
- `reports/figures/architecture_bakeoff_by_level.png`,
  `reports/figures/architecture_reconciliation.png`, `reports/figures/architecture_search.png`
- `tests/backtest/test_experiment_instrumentation.py`, `tests/models/test_deep_registry.py`,
  `tests/models/test_deep_subprocess.py`
- `tests/scripts/test_architecture_bakeoff.py`,
  `tests/scripts/test_archive_architecture_measurements.py`, `tests/scripts/test_deep_search.py`,
  `tests/scripts/test_export_architecture_bakeoff.py`
- `tests/utils/test_tracking.py`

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

1. **The deep entrants and LightGBM do not use feature-matched inputs.** Deep models consume
   target history only; LightGBM retains the repository's calendar, price, and lag features.
   This is an end-to-end forecaster comparison, not an architecture-only ablation.
2. **Three final seeds and four rolling folds leave wide uncertainty for neural models.**
   DLinear's rolling 95 percent interval is 0.924472 to 1.068516, and MambaSSM's is 1.271081 to
   1.793817. The comparison still separates every deep model from LightGBM at every level under
   the preregistered fold-spread rule, but it does not estimate performance on other datasets or
   longer budgets.
3. **Variance-weighted MinT is incomplete or unstable.** Fold 2 covariance estimates were not
   positive definite for LightGBM, and measured solves on later folds could be slow and degrade
   WRMSSE. It remains in `reports/reconciliation.jsonl` but is excluded from the complete-method
   ranking.
4. **TopDown and MiddleOut remain inapplicable.** M5 is cross-classified rather than a strict
   tree, and the library refusals are published instead of converted to invented measurements.
5. **The neural speed comparison is CPU-only.** MPS was unavailable in the sandbox.
   MambaSSM uses mambapy, not the fused CUDA reference implementation, so the measured runtime
   does not test published `mamba_ssm` speed claims.

Inherited limitations outside the completed architecture slice:

6. **The legacy general-model reconciliation table covers `fold_4` and the holdout only**, and
   5 of the 11 pre-bakeoff base models. The new six-model architecture section separately covers
   all five windows and all three seeds.
7. **Legacy reconciliation WRMSSE for folds other than the old Table 3 base model is marked NOT
   RECOMPUTABLE.** The new architecture archive does not share this limitation; every complete
   method is recomputed from saved final forecasts.
8. **`MinT(shrink)` fails on a library shape error, not on memory.** The published note carries
   `ValueError: all the input arrays must have same number of dimensions...` after about 9.0
   minutes. Whether that is a `hierarchicalforecast` bug, a wrong argument shape here, or a
   consequence of the 28-column residual sample was not determined. ADR 0005 records the
   full-hierarchy shrinkage estimate as **unmeasured**, which is accurate, but the reason is
   less well characterised than it should be.
9. **Reconciliation residuals come from a 28-column window**, the preceding fold's
   out-of-sample errors. That is thin for a variance estimate. Concatenating several preceding
   folds is the obvious next step.
10. **The all-zeros WRMSSE (5.3907) is high.** RMSSE for an all-zeros forecast is
   `sqrt(mean(y^2)/scale)`, so 5.39 is plausible when a series' mean squared level greatly
   exceeds its mean squared difference, and it is consistent across all five splits
   (5.3152 ± 0.0888). The expected value was not derived independently.
11. **`peak_rss_gb` is process-wide**, so the baseline models appear to use 5.5 GB. That is the
   scoring context the engine already holds, not the model's own footprint. The table caption
   says so, but the column still misleads at a glance.
12. **Coverage is reported, not gated.** `--cov-fail-under=80` is not in the CI test step,
   because the tests needing the full M5 panel skip on the runner and drag measured coverage
   below the threshold for reasons unrelated to test quality. `fail_under = 80` remains in
   `[tool.coverage.report]`.
13. **The holdout is the M5 private-leaderboard window**, which the community has collectively
   seen. The score is comparable to that leaderboard but is not an out-of-time result relative
   to the literature.
14. **Diagram geometry is gated but has never returned a PASS on this machine.**
   `scripts/check_diagram_text.py` and `make diagrams-check` are wired into the docs-drift
   workflow. On the development machine Mermaid CLI cannot initialise Chromium, so no
   rendered geometry PASS is claimed and no SVG export is committed. The 22 diagram sources
   were audited to carry the required top-level `htmlLabels: false` directive.
15. **Figure byte drift is a local reproducibility gate.** PNG bytes can vary with fonts or
    Matplotlib builds across operating systems. The check is intentionally kept out of the
    cross-platform workflow until rendering runs in one canonical environment.

---

## 4. Verification status

| Check | Status |
|---|---|
| `ruff check .` | PASS, zero errors, zero undocumented suppressions |
| `ruff format --check .` | PASS, 127 files |
| `mypy --strict hierarchy metrics reconciliation models/protocols.py` | PASS, 15 files |
| `pytest -q` | PASS, 254 passed in 50.37 s |
| `scripts/check_results_table.py --check` | PASS, canonical tables match the general metrics plus bounded architecture archive |
| `scripts/export_architecture_bakeoff.py --check` | PASS, JSON, CSV, three figures, README, and results prose are byte-reproducible |
| `make figures-check` | PASS, all 5 legacy figures match fresh renders |
| Architecture figure visual QA | PASS, all 3 inspected at original resolution |
| `scripts/check_tree.py --check` | PASS, README tree includes tracked and visible non-ignored files |
| `uv sync --locked --offline` | PASS, 195 packages resolved and 157 checked |
| U+2014 scan | PASS, no matches outside ignored raw and environment directories |
| Artifact bounds | PASS, 1,080 base rows, 108 figure reconciliation rows, 98,804-byte summary, 477,759-byte archive |
| Weight parity, 42,840 rows | PASS, `max abs diff 5.000e-13` |
| Leakage sentinel, all 5 cutoffs | PASS, all 30 feature columns bit-identical |
| `metrics.jsonl` byte-identical across two cold runs | PASS (`diff -q`, no output) |
| Anti-fabrication negative control | PASS, an edited table digit fails the check |
| Renderer refusal of fixture rows | PASS, synthetic rows and both bypass flags rejected |
| `tests/test_repo_text.py` em dash guard | PASS, verified by injecting one and watching it fail |
| `bash scripts/verify_fresh_clone.sh` for this slice | NOT RUN. By design it clones committed HEAD, so the owner-authorized uncommitted working tree would be excluded and a pass would be misleading. The last committed-HEAD run passed; CI will exercise the new tree after owner review and commit |
| `docker build` plus the container synthetic run | PASS from a throwaway clone of committed HEAD: build succeeds and `docker run --rm -e FORECAST_ACCELERATOR=cpu <image> make all-synthetic` exits 0 through all four stages, with synthetic WRMSSE matching the host-side run to four decimals |
| Model protocol conformance | PASS, 43 passed; both LightGBM rows are really fitted against the synthetic fixture, so the determinism test covers all 13 registered models |
| Conformance without the ignored fixture artifacts | PASS, 43 passed with `data/synthetic/weights.parquet` and `summing_matrix.npz` moved away, confirming the suite depends only on the seven committed fixture files |
| Diagram source directives | PASS, 22 of 22 carry the required top-level init |
| `scripts/check_diagram_text.py` geometry render | NOT RUN, Chromium initialisation fails on the development machine, so no geometry PASS is claimed |
| `make diagrams` SVG export | NOT RUN, same Chromium failure, so no SVG is committed |
| GitHub Actions | NOT RUN. Both workflows are committed and every command in them was run locally, but the matrix `{ubuntu, macos-14, windows} x {3.12, 3.13}` has never executed. Windows is the least tested; `sys.path` handling is the likeliest thing to break there |

---

## 5. Measured numbers and the config that produced them

**Architecture bakeoff (`cfg/workflow_m5_full.yaml`, `cfg/model_registry.yaml`,
`cfg/deep_best.json`; seeds 1337, 2027, 4099; CPU fallback)**

Regenerate the summary and all three figures:

```bash
UV_CACHE_DIR=/private/tmp/hf-uv-cache MPLCONFIGDIR=/private/tmp/hf-mpl-cache \
  uv run --frozen python scripts/export_architecture_bakeoff.py
```

Inspect the exact full-precision ranking:

```bash
jq '.models | with_entries(.value = {
  rolling: .value.rolling,
  holdout: .value.holdout,
  compute: .value.compute
})' reports/architecture_bakeoff_leaderboard.json
```

| Model | rolling WRMSSE | fold SD | seed SD | holdout WRMSSE | parameters | mean fit/fold (s) | max RSS (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM-Tweedie (direct) | **0.657309** | 0.068625 | 0.003691 | 0.648742 | 19,200 | 36.471 | 4.990 |
| SeasonalNaive(7) | 0.925621 | 0.067304 | 0.000000 | 0.847017 | 0 | 0.000 | 2.103 |
| DLinear | 0.996494 | 0.055629 | 0.028993 | 0.846098 | 4,760 | 2.004 | 4.936 |
| PatchTST | 1.164335 | 0.042215 | 0.028407 | 1.013473 | 20,636 | 3.030 | 5.093 |
| N-HiTS | 1.317089 | 0.045669 | 0.059417 | 1.316550 | 713,261 | 2.725 | 5.236 |
| MambaSSM | 1.532449 | 0.068209 | 0.105215 | 1.399808 | 3,148 | 21.737 | 4.941 |

Rolling confidence intervals are 95 percent t intervals across three seed-level four-fold means.
Fold SD is computed separately across the four temporal fold means. MambaSSM is
`mambapy==1.2.0`, a pure-PyTorch reimplementation, not the authors' `mamba_ssm` CUDA kernel.
No speed claim about the reference CUDA kernel is supported. MPS was unavailable in the sandbox,
so every row records the measured CPU fallback.

**Historical repository measurements before the multi-seed architecture slice**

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
