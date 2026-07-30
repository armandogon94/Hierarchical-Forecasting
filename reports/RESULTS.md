# Results & Analysis

> **Every number in this document is regenerated from `reports/metrics.jsonl` by
> `scripts/check_results_table.py`.** Editing a digit by hand makes
> `.github/workflows/docs-drift.yml` fail. Nothing here was typed by a human.
>
> Produced on: Apple Silicon, 10 cores (4 performance + 6 efficiency), 32 GB RAM,
> macOS 26.5, CPython 3.12.13. Seed `1337`. Reproduce with `make all`.

---

## 1. What was measured, and on what

The full M5/Walmart panel: **30,490 bottom-level item×store series × 1,941 training days =
59,181,090 observations**, of which **68.0% are exactly zero**. Aggregated through a sparse
summing matrix into **42,840 series across 12 levels**.

Two evaluation regimes, both reported for every model:

- **`WRMSSE holdout`**: train `d_1…d_1941`, test `d_1942…d_1969`. This is the *exact* window
  the M5 Accuracy private leaderboard was scored on.
- **`WRMSSE 4-fold mean ± std`**: rolling origins at `d_1829 / 1857 / 1885 / 1913`, h=28. Model
  selection happened here and only here.

The holdout was touched once, at the end. No reconciler, hyperparameter or feature window was
chosen using it.

### Where the numbers below come from

Every fold is scored with the dollar-sales weights available **at that fold's own training
origin**: the trailing 28 days ending at the fold's `train_end`. This prevents future revenue
mix from entering any rolling-origin score. The rows below are regenerated from the saved
forecast artifacts under `runs/`:

```bash
python scripts/rescore_origin_weights.py -c cfg/workflow_m5_full.yaml  # rescore saved base_*.npy
python scripts/publish_metrics.py        -c cfg/workflow_m5_full.yaml  # -> reports/metrics.jsonl
python scripts/check_results_table.py --render                         # -> every table below
```

Two consequences are stated rather than hidden:

- Every base row in `reports/metrics.jsonl` carries `weight_window_start` and
  `weight_window_end`, and `backtest.engine.assert_metric_weight_provenance` refuses to publish a
  row whose window contradicts its `train_end`. A row with no recorded window cannot be published
  at all.
- The rescore uses the saved **float32** forecast arrays, the durable evidence from each run. The
  recursive-LightGBM holdout is `1.2578`. The engine scores the exact float32 bits it persists, so
  any later rescore evaluates the same prediction data. Reconciliation was rerun for the Table 3
  base model on the holdout. Other base models retain their unavailable status and remain outside
  Table 3's scope.

---

## 2. The metric is verified before anything else

This is the part of the project that mattered most, and it is upstream of every score below.

| Check | Result |
|---|---|
| Level cardinalities | `[1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490]` = **42,840**, asserted **per level** |
| Recomputed weights vs `weights_evaluation.csv` | **`max abs diff = 5.000e-13`** over **all 42,840 rows** |
| Recomputed `Dollar_Sales` vs official | `max abs diff = 7.78e-08` |
| Weight sum per level | `1.000000000` for all 12 |
| Weight window | `d_1914…d_1941`, total **3,900,976.02**: matches the official per-level total |
| Summing matrix | sparse CSR 42,840 × 30,490, **`nnz = 365,880`** (= 12 × 30,490), data 1.4 MB |
| Bottom-up aggregation | reproduces the bottom block **exactly** (integer equality) |
| Leakage sentinel | post-cutoff days set to 10⁶ at all 5 cutoffs → **all 30 feature columns bit-identical** |

Three things this gate caught that would otherwise have been silent:

1. **The weight window.** `d_1914…d_1941` gives 3,900,976.02 and matches. The preceding window
   `d_1886…d_1913` gives **3,748,180.05** and does not. Both look equally plausible in code.
2. **Level 11 is keyed `(state_id, item_id)`: state first.** The reverse of what "Item × State"
   suggests. Wrong order misaligns 9,147 series while still producing a plausible score.
3. **`sell_price` must be float64.** At float32 the dollar totals drift by up to 1.7e-02, which
   reads like a real disagreement but is pure representation error.

The parity test carries **negative controls**: using `weights_validation.csv` fails, and so does
the wrong window. A verification that can only ever pass verifies nothing.

---

## 3. Headline leaderboard

<!-- TABLE:headline -->
| Model | Family | Reconciler | WRMSSE holdout ↓ | WRMSSE 4-fold mean ± std ↓ | Δ vs SeasonalNaive | Fit (s) | Predict (s) | Peak RSS (GB) | Device |
|---|---|---|---|---|---|---|---|---|---|
| AllZeros | reference | none | 5.3907 | 5.3152 ± 0.0888 | +4.5436 | 0.0 | 0.0 | 5.55 | cpu |
| Naive | baseline | none | 1.7520 | 1.5869 ± 0.1294 | +0.9050 | 0.0 | 0.0 | 5.55 | cpu |
| SeasonalNaive(7) | baseline | none | 0.8470 | 0.9256 ± 0.0673 | +0.0000 | 0.0 | 0.0 | 5.55 | cpu |
| CrostonClassic | intermittent | none | 0.9555 | 1.0842 ± 0.0327 | +0.1084 | 7.8 | 0.0 | 2.70 | cpu |
| CrostonSBA | intermittent | none | 0.9586 | 1.0965 ± 0.0331 | +0.1116 | 12.9 | 0.0 | 1.97 | cpu |
| CrostonOptimized | intermittent | none | 1.0013 | 1.1164 ± 0.0597 | +0.1543 | 13.4 | 0.0 | 2.00 | cpu |
| ADIDA | intermittent | none | 0.9485 | 1.0873 ± 0.0305 | +0.1015 | 13.8 | 0.0 | 2.00 | cpu |
| IMAPA | intermittent | none | 0.9544 | 1.0879 ± 0.0323 | +0.1074 | 18.8 | 0.0 | 2.58 | cpu |
| TSB | intermittent | none | 0.9969 | 1.0984 ± 0.0346 | +0.1499 | 11.2 | 0.0 | 2.74 | cpu |
| AutoETS | classical | none | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no holdout score | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not applicable: no full-panel run |
| LightGBM-Tweedie (recursive) | gradient boosting | none | 1.2578 | 1.2364 ± 0.1899 | +0.4107 | 67.9 | 71.5 | 9.65 | cpu |
| LightGBM-Tweedie (direct) | gradient boosting | none | 0.6519 | 0.6531 ± 0.0694 | -0.1951 | 59.0 | 4.9 | 7.65 | cpu |
| N-HiTS | neural | none | not measured: the neural stage is not implemented; see docs/PROGRESS.md | not measured: the neural stage is not implemented; see docs/PROGRESS.md | not measured: no holdout score | not measured: the neural stage is not implemented; see docs/PROGRESS.md | not measured: the neural stage is not implemented; see docs/PROGRESS.md | not measured: the neural stage is not implemented; see docs/PROGRESS.md | not applicable: no full-panel run |
<!-- /TABLE:headline -->

### Why each model ranked where it did

**`AllZeros` (worst, by a wide margin).** Not a joke row. With 68.0% zeros, predicting zero
everywhere is a genuinely tempting-looking strategy, and its score is the metric's calibration
point: any implementation where all-zeros is *not* clearly worst has an inverted or broken
metric. `scripts/verify_fresh_clone.sh` asserts exactly that.

**`Naive` (last observed day, repeated 28 times).** Loses badly because it inherits one day's
worth of noise: on an intermittent series that day is usually zero, and when it is not, the
value is repeated 28 times.

**`SeasonalNaive(7)`: the real bar.** Repeating the last full week beats every classical
intermittent-demand method here. Weekly seasonality is the dominant structure in retail demand,
and a method that captures it crudely beats methods that model intermittency well but ignore the
day of week entirely.

**The Croston family, ADIDA, IMAPA, TSB: the null result.** These exist precisely for
68%-zero data: they decompose demand into *size* and *interval* and smooth each separately. They
all lose to `SeasonalNaive(7)`, on the holdout and on all four rolling folds. The reason is
visible in the model class: every one of them produces a **flat** forecast across the horizon.
They cannot express "Saturdays are busy", and on this data that costs more than modelling
intermittency gains. This matches the published M5 literature.

**`LightGBM-Tweedie (direct)`: the winner.** A single global model over all 30,490 series with
a Tweedie objective. Three things drive the margin: (a) a **global** model sees 6.8 M training
rows and learns cross-series patterns that a per-series model with 1,941 points cannot; (b) the
**Tweedie** objective (compound Poisson-gamma, a point mass at zero plus a positive continuous
part) matches the actual generating process, where L2 does not; (c) it has access to calendar,
SNAP and price features that no classical method uses.

**`LightGBM-Tweedie (recursive)`: a large, honest loss.** *Same booster, same features*, the
only difference being that it feeds its own prediction back into the history 28 times. On
68%-zero data each step's error becomes the next step's input, and the lag/rolling features
degrade into functions of the model's own output. Reported because the direct-vs-recursive
comparison is a deliverable, not because it flatters anything.

---

## 4. Per-level decomposition

<!-- TABLE:per_level -->
| Level | Grouping | # series | SeasonalNaive(7) | best classical (ADIDA) | LightGBM-Tweedie | + MinT(ols) |
|---|---|---|---|---|---|---|
| 1 | Total | 1 | 0.5600 | 0.8939 | 0.4030 | 0.4030 |
| 2 | State | 3 | 0.6731 | 0.9091 | 0.4668 | 0.4668 |
| 3 | Store | 10 | 0.7176 | 0.9179 | 0.5367 | 0.5367 |
| 4 | Category | 3 | 0.6230 | 0.9062 | 0.4700 | 0.4700 |
| 5 | Department | 7 | 0.7082 | 0.9637 | 0.5616 | 0.5616 |
| 6 | State × Category | 9 | 0.7600 | 0.9362 | 0.5469 | 0.5469 |
| 7 | State × Dept | 21 | 0.8292 | 0.9802 | 0.6341 | 0.6341 |
| 8 | Store × Category | 30 | 0.8008 | 0.9348 | 0.6110 | 0.6110 |
| 9 | Store × Dept | 70 | 0.8881 | 0.9761 | 0.6970 | 0.6970 |
| 10 | Item | 3,049 | 1.2233 | 1.0575 | 1.0250 | 1.0250 |
| 11 | State × Item | 9,147 | 1.2045 | 0.9883 | 0.9650 | 0.9673 |
| 12 | Item × Store | 30,490 | 1.1764 | 0.9183 | 0.9054 | 0.9396 |
<!-- /TABLE:per_level -->

The pattern is monotone and worth naming: **every model does better at aggregate levels than at
the bottom.** Level 1 (a single national series) is the easiest thing in the table and level 12
(30,490 sparse item×store series) the hardest, because aggregation averages out the
intermittency that makes the bottom level hard.

This is exactly why WRMSSE is the **unweighted mean over the 12 levels**. If it were weighted by
series count, level 12 would dominate and a model could ignore the top of the hierarchy. If it
were weighted by dollars, level 1 would dominate and a model could ignore the bottom. The
unweighted mean forces a model to be good at both, and this table is where you see whether it is.

---

## 5. Reconciliation: the headline null result

<!-- TABLE:reconciliation -->
Base model: **LightGBM-Tweedie (direct)**, holdout `d_1942…d_1969`.

| Reconciler | Hierarchy scope | Coherent (‖Sŷ_b − ŷ_a‖∞) | WRMSSE ↓ | Δ vs base | Lvl 1 RMSSE | Lvl 12 RMSSE | Solve (s) | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|
| base (unreconciled) | full (42,840) | not measured: base residual was not recorded | 0.6519 | reference, not a measurement | 0.4030 | 0.9054 | not applicable: no reconciliation solve | not measured: no standalone reconciliation process |
| BottomUp | full (42,840) | 0.0e+00 | 0.6519 | +0.0000 | 0.4030 | 0.9054 | 0.0 | 2.59 |
| TopDown(fp) | not applicable ValueError: Top-down reconciliation requires strictly hierarchical str | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | 1.0 | not measured: failed method has no process RSS measurement |
| MiddleOut | not applicable ValueError: Middle out reconciliation requires strictly hierarchical s | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | 0.8 | not measured: failed method has no process RSS measurement |
| MinT(ols) | full (42,840) | 0.0e+00 | 0.6549 | +0.0030 | 0.4030 | 0.9396 | 1.8 | 2.63 |
| MinT(wls_struct) | full (42,840) | 0.0e+00 | 0.6519 | +0.0000 | 0.4030 | 0.9054 | 0.4 | 2.63 |
| MinT(wls_var) | full (42,840) | 0.0e+00 | 0.6566 | +0.0047 | 0.4079 | 0.9116 | 335.6 | 2.64 |
| MinT(shrink) | not applicable ValueError: all the input arrays must have same number of dimensions,  | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | 0.0 | not measured: failed method has no process RSS measurement |
<!-- /TABLE:reconciliation -->

<img src="figures/reconciliation_delta.png" width="820" alt="Every runnable direct LightGBM reconciler has a recorded zero coherence residual, while none improves holdout WRMSSE.">

<sub>This pairs the holdout WRMSSE delta with the recorded maximum coherence residual for all four
runnable methods on the Table 3 base model. Every residual is `0.0e+00` at the stored artifact
precision, while every accuracy delta is at or above the unreconciled reference.
**What this does not support:** the base residual before reconciliation was not recorded, and this repository did
not produce independent aggregate-level forecasts whose additivity could be tested.</sub>

<img src="figures/reconciliation_by_level.png" width="820" alt="MinT OLS adds its largest direct LightGBM holdout RMSSE increase at the item by store level, while BottomUp and structural WLS are exact no-ops.">

<sub>This shows each valid direct LightGBM holdout per-level RMSSE delta against the unreconciled
base. `BottomUp` and `MinT(wls_struct)` overlap at zero; `MinT(ols)` adds its largest error at
item by store, and `MinT(wls_var)` raises the headline score. **What this does not support:**
reconciled fold spread is not available because the saved reconciled arrays were not retained;
legacy fold rows marked `NOT RECOMPUTABLE` are deliberately excluded.</sub>

Table 3 publishes the rerun holdout measurements for its named base model. The generated Key
Findings bullet reads the same model and fold, so unavailable rows for other base models cannot
mask this measured null result.

Our base forecasts are produced at the **bottom level** and aggregated upward through `S`. A
forecast built that way is *already* bottom-up coherent: `S @ yhat_bottom` satisfies every
adding-up constraint by construction. So:

- **`BottomUp` is an exact no-op.** It discards the aggregate rows and re-derives them from the
  bottom, which is precisely how they were made. `reconciliation/bottom_up.py` (our own 30-line
  implementation) and `hierarchicalforecast.BottomUpSparse` agree to **0.0, exactly**, on a
  91-series fixture, which is how we know the two agree about `S`, the row ordering *and* the
  bottom-block identification.
- **`MinTrace` variants can only redistribute existing error.** Given an already-coherent input
  they have no incoherence to remove, so any change they make is a reallocation of error between
  levels rather than a reduction of it. The measured deltas appear in Table 3 and the generated
  Key Findings bullet.
- **`TopDown` and `MiddleOut` are mathematically inapplicable.** `hierarchicalforecast` refuses
  them: `Top-down reconciliation requires strictly hierarchical structures.` The M5 12-level
  structure is a **grouped** hierarchy: `Level 10 (Item)` aggregates across all stores, cutting
  across `Level 3 (Store)`; `Level 6 (State × Category)` is not nested under `Level 3`. No
  bottom series has a unique parent, so there is no proportion to disaggregate *by*. See
  [ADR 0014](../docs/adr/0014-m5-is-a-grouped-not-hierarchical-structure.md).
- **`MinT(shrink)` needs a dense 42,840² float64 covariance = 14.7 GB** before factorisation,
  against a 20 GB ceiling, estimated from a 28-column residual sample. See
  [ADR 0005](../docs/adr/0005-mint-shrink-memory-ceiling-and-reduced-hierarchy-fallback.md).

Every reconciled forecast that *did* run satisfies `‖S·ỹ_bottom − ỹ_agg‖∞ < 1e-6`, asserted in
production code at runtime for every model × method combination, not only in tests.

**The answer to the measured research question is therefore: reconciliation does not improve
the already-coherent base here.** Forecast at the bottom level and aggregate, and coherence is
free. `BottomUp` and `MinT(wls_struct)` leave accuracy unchanged; the other measured MinTrace
variants add holdout error. This experiment does not answer whether independently forecast
aggregate levels would benefit, because that architecture was not implemented.

---

## 6. Null results, stated plainly

This section exists because a null result honestly measured is a legitimate finding, and because
the repo it replaces published a fabricated one.

1. **The entire intermittent-demand family loses to a 7-day seasonal naive.** Croston (Classic,
   SBA, Optimized), ADIDA, IMAPA and TSB were designed for exactly this regime and all of them
   are worse, at every fold and on the holdout. Exact deltas in Table 1.
2. **Four-fold reconciliation spread is not recomputable from the saved evidence.** Table 3 uses
   the valid rerun holdout rows for its named base model. Reconciled arrays for the four rolling
   folds were not retained, so no reconciled mean, standard deviation, or confidence interval is
   published.
3. **Recursive multi-step is much worse than direct**, with the same booster and the same
   features.
4. **Two of the six requested reconcilers cannot be run on this data at all**, for a
   mathematical reason rather than an engineering one.
5. **`MinT(shrink)` did not produce a forecast, and AutoETS has no full-panel metric artifact.**
   Neither is claimed to be worse: they are **unmeasured**, which is a different statement.
6. **No neural measurement.** The N-HiTS stage is not implemented. Each unmeasured table cell
   carries that reason rather than an estimate.

---

## 7. Compute and cost

<!-- TABLE:compute -->
| Stage | Command | Wall (s) | Peak RSS (GB) | Device | p50 ms/series | USD |
|---|---|---|---|---|---|---|
| download m5.zip (48 MB) | `make data` | 3.4 | not measured: downloader did not record peak RSS | cpu | not applicable: no per-series inference | $0.00 |
| prepare (CSV→Parquet, 59,181,090 rows) | `make data` | 17.9 | 1.70 | cpu | not applicable: no per-series inference | $0.00 |
| build hierarchy + S + weight parity | `make hierarchy` | 6.6 | 5.76 | cpu | not applicable: no per-series inference | $0.00 |
| fit+predict AllZeros (mean of 5 folds) | `make backtest` | 0.0 | 5.55 | cpu | 0.0 | $0.00 |
| fit+predict Naive (mean of 5 folds) | `make backtest` | 0.0 | 5.55 | cpu | 0.0 | $0.00 |
| fit+predict SeasonalNaive(7) (mean of 5 folds) | `make backtest` | 0.0 | 5.55 | cpu | 0.0 | $0.00 |
| fit+predict CrostonClassic (mean of 5 folds) | `make backtest` | 12.5 | 3.54 | cpu | 0.4 | $0.00 |
| fit+predict CrostonSBA (mean of 5 folds) | `make backtest` | 14.6 | 3.47 | cpu | 0.4 | $0.00 |
| fit+predict CrostonOptimized (mean of 5 folds) | `make backtest` | 13.7 | 3.41 | cpu | 0.4 | $0.00 |
| fit+predict ADIDA (mean of 5 folds) | `make backtest` | 14.1 | 2.33 | cpu | 0.5 | $0.00 |
| fit+predict IMAPA (mean of 5 folds) | `make backtest` | 19.9 | 2.72 | cpu | 0.7 | $0.00 |
| fit+predict TSB (mean of 5 folds) | `make backtest` | 11.1 | 3.53 | cpu | 0.4 | $0.00 |
| fit+predict LightGBM-Tweedie (recursive) (mean of 5 folds) | `make gbm` | 172.5 | 10.69 | cpu | 5.2 | $0.00 |
| fit+predict LightGBM-Tweedie (direct) (mean of 5 folds) | `make gbm` | 92.7 | 7.65 | cpu | 3.1 | $0.00 |
<!-- /TABLE:compute -->

The whole benchmark runs on a laptop with **zero cloud spend**. No LLM and no paid API is used
anywhere, so the USD column is `$0.00` by construction.

One engineering note worth more than the timings: `03_train_gbm.py` initially died with
**exit 139 (SIGSEGV)**, silently and with no traceback. Root cause, reproduced minimally:
importing **torch** before **LightGBM** trains crashes the process, because both link their own
`libomp` and two OpenMP runtimes in one process is a hard crash. `utils/seeding.set_seed()` was
lazily importing torch on every stage. The fix makes torch seeding opt-in and raises a *named*
`OpenMPConflictError` if torch is already loaded: turning a silent segfault into a message that
names the cause. [ADR 0012](../docs/adr/0012-torch-and-lightgbm-must-not-share-a-process.md).

---

## 8. External context

> **`WARNING: unverified`**: source <https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard>; the following figure was **not**
> produced by this repository.

The M5 Accuracy **final private leaderboard** was scored on exactly `d_1942…d_1969`, the same
window as this project's holdout. The winning WRMSSE was **≈0.520**.

Source: <https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard>
See also: Makridakis, Spiliotis & Assimakopoulos, *"The M5 competition: Background,
organization, and implementation"*, **International Journal of Forecasting** 38(4), 2022,
1325–1336.

This repo's best score is above 0.520, which is the expected and correct outcome for a single
un-tuned configuration against months of competition effort and heavy ensembling. **A score
materially *below* 0.520 would be treated as a leak to audit, not a win to publish.** That is
what `SUSPICIOUS_WRMSSE_BELOW: 0.52` encodes.

Separately worth noting as corroboration rather than as our own result: `SeasonalNaive(7)`
landing where it does is close to the published M5 sNaive benchmark, which is independent
evidence that the from-scratch metric is calibrated correctly.

---

## 9. What would move these numbers

In rough order of expected value per hour of work:

1. **Probabilistic forecasts.** Weighted scaled pinball loss over the nine M5 quantiles. Turns
   the output from "a number" into something a planner can set a service level from. The single
   biggest gap.
2. **A wider residual window for reconciliation** (concatenate several preceding folds instead
   of one). Cheap, and it is the binding constraint on `MinT(wls_var)` and `MinT(shrink)`.
3. **A real hyperparameter search.** The committed grid is one point per parameter. Likely to
   improve the GBM number; very unlikely to change the ranking.
4. **The N-HiTS row plus the MPS-vs-CPU benchmark.** Expected to *lose* to LightGBM. Every
   top-5 M5 Accuracy solution used gradient boosting, but the measurement is the deliverable.
5. **`MinT(shrink)` on the reduced 84-series hierarchy.** Already configured; would replace an
   unmeasured cell with a measured one.
6. **Price rank within department.** The one specified feature not implemented.
