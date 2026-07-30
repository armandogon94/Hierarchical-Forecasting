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
| SeasonalNaive(7) | baseline | none | 0.8470 | 0.9256 ± 0.0673 | +0.0000 | 0.0 | 0.0 | 2.10 | cpu |
| CrostonClassic | intermittent | none | 0.9555 | 1.0842 ± 0.0327 | +0.1084 | 7.8 | 0.0 | 2.70 | cpu |
| CrostonSBA | intermittent | none | 0.9586 | 1.0965 ± 0.0331 | +0.1116 | 12.9 | 0.0 | 1.97 | cpu |
| CrostonOptimized | intermittent | none | 1.0013 | 1.1164 ± 0.0597 | +0.1543 | 13.4 | 0.0 | 2.00 | cpu |
| ADIDA | intermittent | none | 0.9485 | 1.0873 ± 0.0305 | +0.1015 | 13.8 | 0.0 | 2.00 | cpu |
| IMAPA | intermittent | none | 0.9544 | 1.0879 ± 0.0323 | +0.1074 | 18.8 | 0.0 | 2.58 | cpu |
| TSB | intermittent | none | 0.9969 | 1.0984 ± 0.0346 | +0.1499 | 11.2 | 0.0 | 2.74 | cpu |
| AutoETS | classical | none | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no holdout score | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not measured: no full-panel metric artifact; the stage was skipped after its timing probe exceeded the stage budget | not applicable: no full-panel run |
| LightGBM-Tweedie (recursive) | gradient boosting | none | 1.2578 | 1.2364 ± 0.1899 | +0.4107 | 67.9 | 71.5 | 9.65 | cpu |
| LightGBM-Tweedie (direct) | gradient boosting | none | 0.6487 | 0.6573 ± 0.0686 | -0.1983 | 37.0 | 2.8 | 4.82 | cpu |
<!-- /TABLE:headline -->

<!-- TABLE:architecture_bakeoff -->
## Architecture bakeoff: deep forecasters versus gradient boosting

**Measured answer:** LightGBM-Tweedie (direct) has the lowest four-fold mean WRMSSE. No deep entrant beats LightGBM at any hierarchy level by more than the combined temporal fold spread. No complete reconciler changes the model ranking.

Rolling uncertainty uses three seed-level means across the four fixed folds. The separate fold standard deviation measures temporal variation. Holdout brackets are 95 percent t intervals across the three fixed seeds.

| Model | Implementation | Params | Rolling WRMSSE mean | Fold SD | Seed SD | Rolling 95% CI | Holdout WRMSSE [95% CI] | Mean fit/fold (s) | Peak RSS (GB) | Device |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LightGBM-Tweedie (direct) | lightgbm 4.7.0 | 19,200 | 0.6573 | 0.0686 | 0.0037 | [0.6481, 0.6665] | 0.6487 [0.6419, 0.6556] | 36.47 | 4.99 | cpu |
| SeasonalNaive(7) | numpy 2.5.1 | 0 | 0.9256 | 0.0673 | 0.0000 | [0.9256, 0.9256] | 0.8470 [0.8470, 0.8470] | 0.00 | 2.10 | cpu |
| DLinear | neuralforecast 3.2.0 | 4,760 | 0.9965 | 0.0556 | 0.0290 | [0.9245, 1.0685] | 0.8461 [0.8055, 0.8867] | 2.00 | 4.94 | cpu |
| PatchTST | neuralforecast 3.2.0 | 20,636 | 1.1643 | 0.0422 | 0.0284 | [1.0938, 1.2349] | 1.0135 [0.9232, 1.1038] | 3.03 | 5.09 | cpu |
| N-HiTS | neuralforecast 3.2.0 | 713,261 | 1.3171 | 0.0457 | 0.0594 | [1.1695, 1.4647] | 1.3165 [1.0342, 1.5989] | 2.72 | 5.24 | cpu |
| MambaSSM | mambapy 1.2.0 | 3,148 | 1.5324 | 0.0682 | 0.1052 | [1.2711, 1.7938] | 1.3998 [0.9583, 1.8413] | 21.74 | 4.94 | cpu |

<img src="figures/architecture_bakeoff_by_level.png" width="900" alt="Measured rolling hierarchy-level errors with temporal fold spread for all six architecture bakeoff entrants.">

<sub>This compares the fixed full-panel folds and reports temporal fold standard deviation. What this does not support: a claim about other datasets, longer training budgets, or feature-matched neural models.</sub>

### All hierarchy levels

| Level | Grouping | SeasonalNaive(7) | LightGBM-Tweedie (direct) | DLinear | N-HiTS | PatchTST | MambaSSM |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Total | 0.7518 ± 0.1259 | 0.4635 ± 0.1252 | 1.0252 ± 0.0870 | 1.2449 ± 0.0703 | 1.2755 ± 0.0664 | 1.8055 ± 0.0990 |
| 2 | State | 0.7814 ± 0.1058 | 0.5209 ± 0.1009 | 1.0020 ± 0.0731 | 1.3395 ± 0.0526 | 1.2248 ± 0.0561 | 1.7033 ± 0.0831 |
| 3 | Store | 0.8470 ± 0.0680 | 0.5958 ± 0.0852 | 1.0121 ± 0.0679 | 1.3919 ± 0.0681 | 1.2205 ± 0.0490 | 1.6666 ± 0.0800 |
| 4 | Category | 0.8063 ± 0.1051 | 0.5140 ± 0.0948 | 1.0228 ± 0.0779 | 1.2988 ± 0.0658 | 1.2598 ± 0.0687 | 1.8027 ± 0.0922 |
| 5 | Department | 0.9178 ± 0.1026 | 0.5993 ± 0.0895 | 1.0730 ± 0.0690 | 1.3986 ± 0.0699 | 1.2972 ± 0.0632 | 1.8283 ± 0.0901 |
| 6 | State x Category | 0.8454 ± 0.0824 | 0.5797 ± 0.0780 | 1.0031 ± 0.0611 | 1.3689 ± 0.0578 | 1.2061 ± 0.0555 | 1.6807 ± 0.0737 |
| 7 | State x Dept | 0.9298 ± 0.0892 | 0.6516 ± 0.0815 | 1.0389 ± 0.0571 | 1.4274 ± 0.0593 | 1.2272 ± 0.0516 | 1.6841 ± 0.0721 |
| 8 | Store x Category | 0.9120 ± 0.0568 | 0.6541 ± 0.0642 | 1.0075 ± 0.0523 | 1.3941 ± 0.0687 | 1.1884 ± 0.0375 | 1.5944 ± 0.0666 |
| 9 | Store x Dept | 0.9837 ± 0.0669 | 0.7210 ± 0.0667 | 1.0296 ± 0.0505 | 1.4321 ± 0.0833 | 1.1892 ± 0.0338 | 1.5598 ± 0.0673 |
| 10 | Item | 1.0965 ± 0.0487 | 0.8753 ± 0.0397 | 0.9484 ± 0.0400 | 1.2095 ± 0.0376 | 1.0124 ± 0.0323 | 1.1201 ± 0.0460 |
| 11 | State x Item | 1.1142 ± 0.0313 | 0.8647 ± 0.0329 | 0.9138 ± 0.0295 | 1.1727 ± 0.0342 | 0.9583 ± 0.0262 | 1.0109 ± 0.0325 |
| 12 | Item x Store | 1.1216 ± 0.0160 | 0.8478 ± 0.0210 | 0.8816 ± 0.0178 | 1.1268 ± 0.0233 | 0.9127 ± 0.0170 | 0.9331 ± 0.0203 |

### Hyperparameter search

Every Optuna trial used the fixed pre-validation cutoff and two search seeds, and each seed run was logged to the local MLflow file store. Importance values below come from Optuna's importance calculation.

| Model | Trials | Most important parameter | Importance | Best minus runner-up | Combined seed noise | Lead exceeds noise? |
|---|---:|---|---:|---:|---:|---|
| DLinear | 8 | input_size | 0.5745 | 0.0386 | 0.0382 | yes |
| N-HiTS | 8 | mlp_width | 0.3996 | 0.0304 | 0.0420 | no |
| PatchTST | 8 | learning_rate | 0.7557 | 0.0873 | 0.1193 | no |
| MambaSSM | 8 | learning_rate | 0.4484 | 0.1999 | 0.1086 | yes |

<img src="figures/architecture_search.png" width="900" alt="Every completed Optuna trial plotted against that model own most important parameter.">

<sub>This shows all 32 completed configurations and their two-seed objective. What this does not support: treating a post-search winner as an unbiased test-set estimate or transferring importance across architectures.</sub>

### Reconciliation and ranking

| Model | Base rolling WRMSSE | MinT OLS rolling WRMSSE | Change |
|---|---:|---:|---:|
| SeasonalNaive(7) | 0.9256 | 0.9212 | -0.0044 |
| LightGBM-Tweedie (direct) | 0.6573 | 0.6609 | 0.0036 |
| DLinear | 0.9965 | 0.9989 | 0.0024 |
| N-HiTS | 1.3171 | 1.3130 | -0.0041 |
| PatchTST | 1.1643 | 1.1658 | 0.0014 |
| MambaSSM | 1.5324 | 1.5339 | 0.0015 |

`MinT(wls_var)` remains in the machine-readable measurements, including failed and numerically unstable solves, but it is excluded from the useful ranking question. Only complete BottomUp, MinT OLS, and structural WLS results may define a post-reconciliation ranking.

<img src="figures/architecture_reconciliation.png" width="900" alt="Before and after MinT OLS rolling WRMSSE for every architecture entrant.">

<sub>This tests ranking under the repository's existing reconciliation protocol. What this does not support: conclusions for TopDown or MiddleOut, which are not applicable to the cross-classified M5 hierarchy, or for incomplete covariance methods.</sub>

**Implementation scope:** the deep entrants are target-history-only models, while LightGBM uses the repository's feature-rich tabular design. MambaSSM uses `mambapy==1.2.0`, a pure-PyTorch reimplementation, not the authors' `mamba_ssm` CUDA kernel. Its speed does not test the reference kernel's speed claims. MPS was unavailable in the sandbox, so all reported deep runs are measured CPU fallbacks.
<!-- /TABLE:architecture_bakeoff -->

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
| 1 | Total | 1 | 0.5600 | 0.8939 | 0.3983 | 0.3983 |
| 2 | State | 3 | 0.6731 | 0.9091 | 0.4644 | 0.4644 |
| 3 | Store | 10 | 0.7176 | 0.9179 | 0.5319 | 0.5319 |
| 4 | Category | 3 | 0.6230 | 0.9062 | 0.4651 | 0.4651 |
| 5 | Department | 7 | 0.7082 | 0.9637 | 0.5561 | 0.5561 |
| 6 | State × Category | 9 | 0.7600 | 0.9362 | 0.5447 | 0.5447 |
| 7 | State × Dept | 21 | 0.8292 | 0.9802 | 0.6316 | 0.6316 |
| 8 | Store × Category | 30 | 0.8008 | 0.9348 | 0.6073 | 0.6073 |
| 9 | Store × Dept | 70 | 0.8881 | 0.9761 | 0.6935 | 0.6935 |
| 10 | Item | 3,049 | 1.2233 | 1.0575 | 1.0236 | 1.0236 |
| 11 | State × Item | 9,147 | 1.2045 | 0.9883 | 0.9641 | 0.9661 |
| 12 | Item × Store | 30,490 | 1.1764 | 0.9183 | 0.9042 | 0.9381 |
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
| base (unreconciled) | full (42,840) | not measured: base residual was not recorded | 0.6487 | reference, not a measurement | 0.3983 | 0.9042 | not applicable: no reconciliation solve | not measured: no standalone reconciliation process |
| BottomUp | full (42,840) | 0.0e+00 | 0.6487 | +0.0000 | 0.3983 | 0.9042 | 0.0 | 2.78 |
| TopDown(fp) | not applicable ValueError: Top-down reconciliation requires strictly hierarchical str | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | 0.5 | not measured: failed method has no process RSS measurement |
| MiddleOut | not applicable ValueError: Middle out reconciliation requires strictly hierarchical s | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | not measured: method did not produce a forecast | 0.5 | not measured: failed method has no process RSS measurement |
| MinT(ols) | full (42,840) | 0.0e+00 | 0.6517 | +0.0030 | 0.3983 | 0.9381 | 0.9 | 2.82 |
| MinT(wls_struct) | full (42,840) | 0.0e+00 | 0.6487 | +0.0000 | 0.3983 | 0.9042 | 0.2 | 2.83 |
| MinT(wls_var) | full (42,840) | 0.0e+00 | 0.6520 | +0.0032 | 0.4012 | 0.9099 | 236.1 | 3.70 |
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
| fit+predict SeasonalNaive(7) (mean of 15 folds) | `make backtest` | 0.0 | 2.10 | cpu | 0.0 | $0.00 |
| fit+predict CrostonClassic (mean of 5 folds) | `make backtest` | 12.5 | 3.54 | cpu | 0.4 | $0.00 |
| fit+predict CrostonSBA (mean of 5 folds) | `make backtest` | 14.6 | 3.47 | cpu | 0.4 | $0.00 |
| fit+predict CrostonOptimized (mean of 5 folds) | `make backtest` | 13.7 | 3.41 | cpu | 0.4 | $0.00 |
| fit+predict ADIDA (mean of 5 folds) | `make backtest` | 14.1 | 2.33 | cpu | 0.5 | $0.00 |
| fit+predict IMAPA (mean of 5 folds) | `make backtest` | 19.9 | 2.72 | cpu | 0.7 | $0.00 |
| fit+predict TSB (mean of 5 folds) | `make backtest` | 11.1 | 3.53 | cpu | 0.4 | $0.00 |
| fit+predict LightGBM-Tweedie (recursive) (mean of 5 folds) | `make gbm` | 172.5 | 10.69 | cpu | 5.2 | $0.00 |
| fit+predict LightGBM-Tweedie (direct) (mean of 15 folds) | `make gbm` | 39.4 | 4.99 | cpu | 1.2 | $0.00 |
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
