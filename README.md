# Hierarchical Demand Forecasting: Coherent forecasts across Walmart's 12-level M5 hierarchy

[![CI](https://github.com/armandogon94/Hierarchical-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/armandogon94/Hierarchical-Forecasting/actions/workflows/ci.yml)
[![docs-drift](https://github.com/armandogon94/Hierarchical-Forecasting/actions/workflows/docs-drift.yml/badge.svg)](https://github.com/armandogon94/Hierarchical-Forecasting/actions/workflows/docs-drift.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A forecasting benchmark over the full **12-level, 42,840-series M5/Walmart hierarchy** that
reimplements the competition's own WRMSSE metric from scratch and *proves it correct* before
training anything. It produces a ranked leaderboard of baseline, intermittent-demand and
gradient-boosted models scored on the exact M5 private-leaderboard window, with every
reconciled forecast checked for coherence at runtime.

The tension that motivated it: a demand planner needs forecasts that **add up**. The sum of
item×store forecasts has to equal the store forecast, which has to equal the national total, but
every technique for enforcing that property also *changes* the numbers.

**When bottom-level forecasts are already coherent by construction, can reconciliation still
improve accuracy, and where does it change error across the hierarchy?**

Method: forecast at the bottom level (30,490 item×store series), aggregate through a sparse
summing matrix, then apply the reconciler family and score all twelve levels with a
weight-verified WRMSSE across four rolling origins plus the leaderboard-comparable holdout.
**The finding: a global LightGBM with a Tweedie objective wins, and the bottom-level forecast
aggregated through `S` is already coherent. `BottomUp` and structural WLS are exact no-ops;
the other runnable MinTrace variants do not improve holdout accuracy.**

| | |
|---|---|
| **Focus** | Hierarchical forecast reconciliation · intermittent demand · metric verification |
| **Data** | M5 / Walmart: 30,490 series × 1,941 days = 59,181,090 observations, 68.0% zero |
| **Stack** | DuckDB · Polars · scipy.sparse · LightGBM · statsforecast · hierarchicalforecast |
| **Output** | `reports/metrics.jsonl`: the single source of every number below |

📄 **[Read the full results & analysis →](reports/RESULTS.md)**

---

## Key Findings

<!-- TABLE:findings -->
- **A global LightGBM with a Tweedie objective reaches 0.6487 WRMSSE** on the exact M5 private-leaderboard window (`d_1942…d_1969`), against **0.8470** for `SeasonalNaive(7)`, an improvement of **0.1983**. Rolling-origin spread: 0.6573 ± 0.0686 over 4 folds.
- **The entire intermittent-demand family LOSES to a 7-day seasonal naive.** Best of them is `ADIDA` at 0.9485 vs **0.8470**; `SeasonalNaive(7)` is better by 0.1015. Croston/ADIDA/IMAPA/TSB were designed for exactly this 68.0%-zero regime and weekly seasonality still beats all of them.
- **Recursive multi-step is far worse than direct.** Same booster, same features: recursive 1.2578 vs direct 0.6487 (**+0.6090**). Feeding 28 predictions back into a 68%-zero history compounds error rather than propagating signal.
- **Forcing coherence buys nothing here, and that is the headline null result.** The best reconciler moves WRMSSE by **+0.0000** (`BottomUp`) and the worst by **+0.0032** (`MinT(wls_var)`). `BottomUp` is an *exact* no-op: a global bottom-level model aggregated through `S` is already coherent, so there is nothing left to reconcile. A further 7 reconciler runs are mathematically inapplicable because M5 is a grouped, not strictly hierarchical, structure (ADR 0014).
- **The metric is calibrated against a fixed reference:** an all-zeros forecast scores 5.3907, and the recomputed dollar-sales weights match Walmart's published `weights_evaluation.csv` to **5.0e-13 across all 42,840 series**. The weight-parity gate runs before scoring.
<!-- /TABLE:findings -->

---

## Results

### Table 1: Headline leaderboard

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

<img src="reports/figures/architecture_bakeoff_by_level.png" width="900" alt="Measured rolling hierarchy-level errors with temporal fold spread for all six architecture bakeoff entrants.">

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

<img src="reports/figures/architecture_search.png" width="900" alt="Every completed Optuna trial plotted against that model own most important parameter.">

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

<img src="reports/figures/architecture_reconciliation.png" width="900" alt="Before and after MinT OLS rolling WRMSSE for every architecture entrant.">

<sub>This tests ranking under the repository's existing reconciliation protocol. What this does not support: conclusions for TopDown or MiddleOut, which are not applicable to the cross-classified M5 hierarchy, or for incomplete covariance methods.</sub>

**Implementation scope:** the deep entrants are target-history-only models, while LightGBM uses the repository's feature-rich tabular design. MambaSSM uses `mambapy==1.2.0`, a pure-PyTorch reimplementation, not the authors' `mamba_ssm` CUDA kernel. Its speed does not test the reference kernel's speed claims. MPS was unavailable in the sandbox, so all reported deep runs are measured CPU fallbacks.
<!-- /TABLE:architecture_bakeoff -->

<img src="reports/figures/fold_spread.png" width="820" alt="Direct LightGBM has the lowest holdout WRMSSE and the lowest four-fold rolling-origin mean among every measured model.">

<sub>This shows the holdout point beside the mean and standard deviation across four rolling
origins for every measured base model; the log axis retains AllZeros as the calibration reference.
Seed `1337`; regenerate with `make figures`. Hardware: Apple Silicon, 10 cores (4P+6E), 32 GB RAM,
macOS 26.5; every model is CPU. **What this does not support:** the four-fold standard deviation
is not a confidence interval, and the holdout is not out of time relative to the M5 literature.
For external context only, the M5 Accuracy competition winner scored ≈0.520 WRMSSE on this
identical window. `WARNING: unverified`; source:
<https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard>. That number was not
produced by this repository.</sub>

<img src="reports/figures/results_by_level.png" width="820" alt="Direct LightGBM has the lowest four-fold mean weighted RMSSE among the displayed models at all twelve M5 hierarchy levels.">

<sub>This shows the four-fold mean weighted RMSSE by level for the calibration reference and
representative measured models; each shaded band is one standard deviation across the four rolling
origins. Direct LightGBM is lowest at every level shown. WRMSSE takes the unweighted mean over
levels, so a model cannot buy a headline score from one level alone.
**What this does not support:** four folds do not define a confidence interval, and the chart
does not isolate why accuracy changes between aggregation levels.</sub>

<img src="reports/figures/gbm_vs_baseline_by_level.png" width="820" alt="Direct LightGBM has lower four-fold mean weighted RMSSE than SeasonalNaive at every hierarchy level.">

<sub>This isolates direct LightGBM against the weekly seasonal baseline across all twelve levels.
Bars show the four-fold mean, error bars show one standard deviation across rolling origins, and
diamonds show the holdout. **What this does not support:** the chart has no reconciliation
comparison, the standard deviation is not a confidence interval, and it does not attribute the
gap to any individual feature or objective.</sub>

---

## Who this is for

**A demand planner or supply-chain analyst.** You need forecasts at twelve aggregation levels
that actually reconcile, and you need to know whether the reconciliation step earns its
compute. Table 3 answers that with a signed delta, including where the answer is "no".

**An ML engineer evaluating metric rigour.** Before any model exists, this repo recomputes all
42,840 official dollar-sales weights and asserts agreement with Walmart's published file to
`5.0e-13`; masks the RMSSE denominator to each series' post-launch window and *proves the mask
changes the answer*; and treats a score below the competition winner as a leak to be audited
rather than a win to be published. The modelling is downstream of that.

---

## Architecture

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif', 'flowchart': {'htmlLabels': false, 'padding': 16, 'nodeSpacing': 60, 'rankSpacing': 70, 'useMaxWidth': true}}}%%
flowchart TD
    Z[("m5.zip · 48 MB<br/>sha256-verified")] -->|00_prepare_data| L[("data/interim/<br/>sales_long.parquet<br/>59,181,090 rows ·<br/>int16 y")]
    Z -->|00_prepare_data| H[("holdout_long.parquet<br/>d_1942..d_1969<br/>SEPARATE FILE")]
    L -->|01_build_hierarchy| S[["S sparse<br/>42,840 x 30,490<br/>365,880 nnz"]]
    L -->|01_build_hierarchy| W[["weights · 42,840<br/>sum=1.0 per level<br/>parity 5.0e-13"]]
    S --> B
    L -->|"02 baselines<br/>02 classical<br/>03 gbm"| B[("runs/run_N/<br/>forecasts/base")]
    B -->|05_reconcile| C[("coherent forecasts<br/>assert ||S y_b -<br/>y_a||inf < 1e-6")]
    W --> E
    H --> E
    C -->|evaluate| E[("reports/metrics.jsonl")]
    E -->|"CI-verified,<br/>never hand-typed"| R["README.md tables"]
    E --> F["reports/figures/"]
    W:::ok
    H:::sep
    classDef ok fill:#14532d,color:#fff
    classDef sep fill:#7a1f1f,color:#fff
```

The key design decision is the **red node**: the holdout actuals for `d_1942…d_1969` live in a
physically separate Parquet file that only the evaluator opens. This prevents a feature builder
from reading them. The second is that
`reports/metrics.jsonl` is the only input to every published table, so a hand-typed digit
cannot survive `make report`.

ADRs: [0001 ungated mirror](docs/adr/0001-ungated-nixtla-mirror-not-kaggle.md) ·
[0002 weight-verified WRMSSE](docs/adr/0002-wrmsse-implemented-from-scratch-and-weight-verified.md) ·
[0003 rolling origin](docs/adr/0003-rolling-origin-backtest-and-leaderboard-comparable-holdout.md) ·
[0004 sparse S](docs/adr/0004-sparse-summing-matrix.md) ·
[0005 MinT-shrink wall](docs/adr/0005-mint-shrink-memory-ceiling-and-reduced-hierarchy-fallback.md) ·
[0006 Tweedie](docs/adr/0006-tweedie-objective-for-intermittent-demand.md) ·
[0007 CPU published](docs/adr/0007-cpu-pinned-in-docker-and-ci-mps-only-locally.md) ·
[0008 libomp](docs/adr/0008-libomp-macos-prerequisite.md) ·
[0009 generated tables](docs/adr/0009-results-tables-are-generated-not-typed.md) ·
[0010 lightning pin](docs/adr/0010-pytorch-lightning-pin-relaxed.md) ·
[0012 torch+LightGBM SIGSEGV](docs/adr/0012-torch-and-lightgbm-must-not-share-a-process.md) ·
[0013 residual source](docs/adr/0013-reconciliation-residuals-come-from-the-preceding-fold.md) ·
[0014 M5 is grouped, not hierarchical](docs/adr/0014-m5-is-a-grouped-not-hierarchical-structure.md)

Full prose and all six diagrams: **[docs/architecture.md](docs/architecture.md)**

---

## The 12-level hierarchy

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif', 'flowchart': {'htmlLabels': false, 'padding': 16, 'nodeSpacing': 60, 'rankSpacing': 70, 'useMaxWidth': true}}}%%
flowchart TB
    L1["L1 · Total · 1"]
    L2["L2 · State · 3"]
    L3["L3 · Store · 10"]
    L4["L4 · Category · 3"]
    L5["L5 · Department · 7"]
    L6["L6 · State x Category · 9"]
    L7["L7 · State x Dept · 21"]
    L8["L8 · Store x Category · 30"]
    L9["L9 · Store x Dept · 70"]
    L10["L10 · Item · 3,049"]
    L11["L11 · State x Item<br/>· 9,147"]
    L12["L12 · Item x Store<br/>· 30,490<br/>68.0% zeros ·<br/>44.1% launch mid-panel"]
    L1 --> L2 --> L3
    L1 --> L4 --> L5
    L2 --> L6 --> L7
    L3 --> L8 --> L9
    L4 --> L10 --> L11 --> L12
    L9 --> L12
    L1:::tot
    L12:::bot
    classDef tot fill:#0b3d91,color:#fff
    classDef bot fill:#7a1f1f,color:#fff
```

**42,840 series across 12 levels.** Look closely at the edges: `L10 Item` aggregates one item
across *all ten stores*, cutting straight across `L3 Store`, and `L6 State×Category` is not
nested under `L3 Store`. This is a **grouped** hierarchy, not a tree: no bottom series has a
unique parent. That single structural fact is why top-down and middle-out reconciliation are
mathematically inapplicable here. This project forecasts at the bottom and aggregates upward.

### Table 2: Per-level WRMSSE decomposition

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

---

## Repository Structure

<!-- TABLE:tree -->
```text
Hierarchical-Forecasting/
├── .dockerignore
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version                                 # 3.12
├── 00_prepare_data.py                              # shim -> datasets/prepare.py
├── 01_build_hierarchy.py                           # shim -> hierarchy/build.py  (S, weights, PARITY GATE)
├── 02_backtest_baselines.py                        # shim -> backtest/engine.py
├── 03_train_gbm.py                                 # shim -> models/gbm.py
├── 04_train_deep.py                                # registry-driven DLinear, N-HiTS, PatchTST, and MambaSSM entrypoint
├── 05_reconcile.py                                 # shim -> reconciliation/run.py
├── Dockerfile
├── LICENSE                                         # MIT + NOTE: code only, not the M5 data
├── Makefile                                        # setup|data|hierarchy|backtest|gbm|reconcile|report|figures|figures-check|test|verify|all
├── README.md                                       # single narrative entrypoint; every table is GENERATED
├── docker-compose.yml
├── pyproject.toml                                  # uv-managed, requires-python >=3.12, ruff+mypy+pytest config
├── uv.lock                                         # committed exact resolution
├── .github/
│   └── workflows/  (2 files)
├── backtest/                                       # rolling-origin driver, restartable per fold
│   ├── __init__.py
│   ├── engine.py
│   ├── leakage.py                                  # sentinel injector: test AND live assertion
│   └── scoring.py
├── cfg/                                            # ALL configuration, ZERO code
│   ├── deep_best.json
│   ├── hierarchy_m5.yaml                           # the 12 levels declared as DATA
│   ├── hierarchy_sample.yaml
│   ├── hierarchy_synthetic.yaml
│   ├── hp_classical.json
│   ├── hp_lightgbm.json
│   ├── hp_nhits.json
│   ├── model_registry.py
│   ├── model_registry.yaml                         # validated architecture identity, training, and search contract
│   ├── schema.py                                   # Pydantic models; a typo fails at LOAD, not hour 2
│   ├── workflow_m5_full.yaml
│   ├── workflow_m5_sample.yaml
│   └── workflow_synthetic.yaml
├── data/                                           # M5 local-only; synthetic/ is the committed offline fixture
│   ├── README.md
│   └── synthetic/  (7 files)
├── datasets/                                       # raw file -> model input. No model logic, no metrics.
│   ├── __init__.py
│   ├── folds.py                                    # index math ONLY; no data access
│   ├── panel.py                                    # unique_id = item_id||'_'||store_id lives HERE
│   └── prepare.py
├── docs/                                           # architecture, ADRs, diagrams, PROGRESS
│   ├── PROGRESS.md
│   ├── SPEC.md
│   ├── adr/  (14 files)
│   ├── architecture.md
│   ├── bakeoff-status.html
│   ├── diagrams/  (6 files)
│   ├── ports.example.md
│   └── specs/
│       ├── origin-weight-rescore.md
│       └── visual-story.md
├── features/                                       # leak-safe: every function takes an explicit cutoff_day
│   ├── __init__.py
│   ├── build.py
│   ├── calendar.py
│   ├── lags.py
│   └── prices.py
├── hierarchy/                                      # the 12-level structure
│   ├── __init__.py
│   ├── aggregate.py
│   ├── build.py
│   ├── spec.py
│   ├── summing_matrix.py                           # scipy CSR 42,840 x 30,490, 365,880 nnz, never dense
│   └── weights.py                                  # official weights recomputed + VERIFIED to 5.0e-13
├── metrics/                                        # stateful accumulators. Never reads a file.
│   ├── __init__.py
│   ├── scaling.py                                  # RMSSE denominator: TRAIN-ONLY, from first non-zero sale
│   └── wrmsse.py                                   # per-series -> per-level weighted -> UNWEIGHTED mean of 12
├── models/                                         # BASE forecasters only. No reconciliation, no metrics, no CV.
│   ├── __init__.py
│   ├── baselines.py
│   ├── deep.py                                     # shared NeuralForecast adapter + mambapy state-space adapter
│   ├── gbm.py                                      # global LightGBM, objective=tweedie, direct AND recursive
│   ├── protocols.py                                # the Forecaster Protocol; mypy --strict enforced
│   └── registry.py
├── reconciliation/                                 # coherence layer, same Protocol shape as a model
│   ├── __init__.py
│   ├── bottom_up.py                                # own ~30-line implementation used for parity checks
│   ├── coherence.py                                # asserts ||S y_b - y_a||inf at RUNTIME
│   ├── methods.py
│   └── run.py
├── reports/                                        # generated docs + bounded machine-readable measurement sources
│   ├── RESULTS.md
│   ├── architecture_bakeoff_leaderboard.csv
│   ├── architecture_bakeoff_leaderboard.json       # generated compact multi-seed summary
│   ├── architecture_bakeoff_measurements.jsonl     # bounded full-panel bakeoff evidence
│   ├── compute.jsonl
│   ├── compute_sample.jsonl
│   ├── deep_search_leaderboard.json
│   ├── figures/  (9 files)
│   ├── metrics.jsonl                               # general full-panel measurements outside the architecture archive
│   ├── metrics_sample.jsonl
│   ├── reconciliation.jsonl
│   └── reconciliation_sample.jsonl
├── scripts/                                        # download, local sample, synthetic fixture, tables, figures, verifier
│   ├── __init__.py
│   ├── archive_architecture_measurements.py
│   ├── capture_screenshots.py
│   ├── check_diagram_text.py
│   ├── check_results_table.py
│   ├── check_tree.py
│   ├── download_data.py
│   ├── export_architecture_bakeoff.py
│   ├── fetch_sample.py
│   ├── make_sample.py
│   ├── make_synthetic_retail.py
│   ├── publish_metrics.py
│   ├── rescore_origin_weights.py
│   ├── run_architecture_bakeoff.py
│   ├── run_deep_search.py
│   └── verify_fresh_clone.sh
├── tests/                                          # MIRRORS the source tree
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_repo_text.py
│   ├── backtest/
│   │   ├── __init__.py
│   │   ├── test_experiment_instrumentation.py
│   │   └── test_scoring.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── test_folds.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── test_leakage.py
│   ├── hierarchy/
│   │   ├── __init__.py
│   │   ├── test_aggregate.py
│   │   ├── test_cutoff_weights.py
│   │   ├── test_summing_matrix.py
│   │   └── test_weights.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── test_scaling.py
│   │   └── test_wrmsse.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── test_deep_registry.py
│   │   ├── test_deep_subprocess.py
│   │   └── test_protocol_conformance.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── test_prepare.py
│   ├── reconciliation/
│   │   ├── __init__.py
│   │   ├── test_methods.py
│   │   ├── test_run_behavior.py
│   │   └── test_weight_provenance.py
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── test_architecture_bakeoff.py
│   │   ├── test_archive_architecture_measurements.py
│   │   ├── test_capture_screenshots.py
│   │   ├── test_check_results_table.py
│   │   ├── test_deep_search.py
│   │   ├── test_export_architecture_bakeoff.py
│   │   ├── test_make_synthetic_retail.py
│   │   ├── test_publish_metrics.py
│   │   └── test_rescore_origin_weights.py
│   └── utils/
│       ├── __init__.py
│       ├── test_resources.py
│       └── test_tracking.py
└── utils/                                          # runs, provenance, logging, seeding, memory guard, plots
    ├── __init__.py
    ├── logging.py
    ├── resources.py                                # peak-RSS sampler + HARD 20 GB guard
    ├── run_meta.py
    ├── runs.py
    ├── seeding.py
    └── tracking.py                                 # local MLflow and resumable Optuna tracking
```
<!-- /TABLE:tree -->

---

## Quickstart

```bash
# 0. Clone.
git clone https://github.com/armandogon94/Hierarchical-Forecasting.git
cd Hierarchical-Forecasting

# 1. Environment. Exact resolution from the committed lockfile.
uv sync --locked
brew install libomp          # macOS only: the lightgbm arm64 wheel needs it

# 2. Run the whole pipeline on the committed synthetic fixture.
#    No network, credentials, Kaggle account, or M5 data.
uv run make all-synthetic

# 3. The real thing: download 48 MB, verify the checksum, run everything.
uv run make all
```

`make all-synthetic` is what CI and `scripts/verify_fresh_clone.sh` run. It regenerates
`data/synthetic/` from seed 1337, exercises the unchanged hierarchy/backtest pipeline, and labels
every metric `synthetic`; the table renderer **mechanically refuses** those numbers.

For local M5-shaped fixture work, run `make data && make sample && make all-sample`.
`data/sample/` is derived from © Walmart M5 rows, remains ignored, and must never be committed.

---

## Pipeline

### `00_prepare_data.py`: CSV → columnar Parquet

Unpivots the 30,490 × 1,941 wide sales matrix in DuckDB, which spills to disk past its
`memory_limit` instead of OOMing. Polars is eager by default and would OOM where DuckDB spills.

#### Output
`data/interim/sales_long.parquet`: `unique_id` (dict), `d` (int16), `y` (int16), **59,181,090
rows**; plus `items.parquet` (30,490), `calendar.parquet` (1,969), `prices_daily.parquet`
(47,735,397). The 853,720 holdout rows live in their own `holdout_long.parquet` file.

#### Usage
```bash
uv run python 00_prepare_data.py -c cfg/workflow_m5_full.yaml
```

### `01_build_hierarchy.py`: The summing matrix, the weights, and the parity gate

**Nothing downstream is meaningful until this prints `WEIGHT PARITY: PASS`.** Builds `S` as a
sparse 42,840 × 30,490 CSR with exactly 365,880 non-zeros, recomputes all 42,840 official
dollar-sales weights from `sales × sell_price` over `d_1914…d_1941`, and joins them against
Walmart's `weights_evaluation.csv` on `(Level_id, Agg_Level_1, Agg_Level_2)`, never
positionally.

#### Output
`data/processed/weights.parquet`, `data/processed/summing_matrix.npz`, and the 12-level table
with per-level weight sums on stdout.

#### Usage
```bash
uv run python 01_build_hierarchy.py -c cfg/workflow_m5_full.yaml --verify-aggregation
```

### `02_backtest_baselines.py`: Rolling-origin backtest

Four rolling origins at `d_1829 / 1857 / 1885 / 1913` plus the holdout. Restartable per fold.

#### Output
`runs/run_N/{run_meta.json, metrics.jsonl, compute.jsonl}` plus one `base_<model>.npy` per
fold per model.

#### Usage
```bash
uv run python 02_backtest_baselines.py -c cfg/workflow_m5_full.yaml
uv run python 02_backtest_baselines.py -c cfg/workflow_m5_full.yaml \
  -m CrostonClassic,CrostonSBA,CrostonOptimized,ADIDA,IMAPA,TSB -p cfg/hp_classical.json
```

### `03_train_gbm.py`: Global LightGBM, Tweedie objective

One model over all 30,490 series on a 6,829,760 × 30 float32 design matrix, in both direct and
recursive multi-step variants. **Must run in its own process** because torch and LightGBM in one
interpreter is a measured SIGSEGV.

#### Output
Two extra model rows per fold, plus the generated
`reports/figures/gbm_vs_baseline_by_level.png` comparison.

#### Usage
```bash
uv run python 03_train_gbm.py -c cfg/workflow_m5_full.yaml -p cfg/hp_lightgbm.json
```

### `04_train_deep.py`: Registry-driven temporal architecture bakeoff

DLinear, N-HiTS, PatchTST, and MambaSSM share one factory, training loop, split, scorer, and local
tracking path. Optuna resumes from `optuna.db`; every seed repeat is also an MLflow run in
`mlruns/`. Both raw stores are ignored. The generated JSON and CSV leaderboards are the
publishable tracking summary.

MambaSSM uses `mambapy==1.2.0`, a pure-PyTorch reimplementation, not the authors'
`mamba_ssm` CUDA kernel. The runner resolves MPS when it is available and records a CPU fallback
otherwise. Models run in separate processes and the runner stops before a new fit if system memory
free falls below 25 percent.

#### Usage

```bash
# Run or resume search, three final seeds, five fixed folds, and reconciliation.
uv run make architecture-bakeoff

# Rebuild the committed leaderboard, figures, and generated prose without retraining.
uv run make architecture-report
```

### `05_reconcile.py`: Coherence across all 12 levels

#### Output
`reports/reconciliation.jsonl`: one row per (model, reconciler, fold) with the measured
coherence residual, solve time, peak RSS and signed Δ WRMSSE.

#### Usage
```bash
uv run python 05_reconcile.py -c cfg/workflow_m5_full.yaml
```

---

## The metric

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif', 'flowchart': {'htmlLabels': false, 'padding': 16, 'nodeSpacing': 60, 'rankSpacing': 70, 'useMaxWidth': true}}}%%
flowchart TD
    A[("train sales · per series")] --> B["find FIRST NON-ZERO sale"]
    B --> C["scale denominator =<br/>mean squared 1-step diff<br/>over POST-LAUNCH<br/>TRAIN DAYS ONLY"]
    C:::danger
    A2[("last 28 train days<br/>d_1914..d_1941<br/>x sell_price")] --> D["dollar sales<br/>3,900,976.02"]
    D --> E["per-level normalised<br/>weights<br/>sum = 1.0 per level"]
    C --> F["per-series RMSSE"]
    F --> G["weighted sum<br/>WITHIN level"]
    E --> G
    G --> H["UNWEIGHTED MEAN<br/>over 12 levels<br/>= WRMSSE"]
    E -.-> V["VERIFIED: max<br/>|our weight -<br/>weights_evaluation.csv|<br/>= 5.0e-13<br/>over all 42,840 rows"]
    V:::ok
    classDef danger fill:#7a1f1f,color:#fff,stroke-width:3px
    classDef ok fill:#14532d,color:#fff
```

The **red node handles the launch-window denominator.** 13,435 of 30,490 series (44.1%) sold nothing in
their first 365 days, so a denominator computed over the whole history averages in hundreds of
zero differences. `tests/metrics/test_scaling.py` builds a synthetic series with 365 leading
zeros and asserts both that the mask gives `29/3` **and** that omitting it gives `30/368`, a
**10.89× inflation** of that series' RMSSE. The test verifies both the masked value and the
result when the mask is removed.

The **green node shows the weight-parity result:** the recomputed weights agree with Walmart's
published file to `max |Δ| = 5.0e-13` across all 42,840 rows, and each level sums to
`1.000000000`. That per-level sum is *what makes* WRMSSE the unweighted mean of twelve scores
rather than something that merely resembles it.

Two negative controls guard the gate: `weights_validation.csv` **fails** parity, and so does
the `d_1886…d_1913` window (3,748,180.05 dollars instead of 3,900,976.02). These controls verify
that the gate rejects the wrong file and window.

**Leakage tripwire.** If the holdout WRMSSE lands materially below ≈0.52, the tripwire flags
possible leakage from features reading past the cutoff, the wrong weights file, or scoring
against the training tail. `SUSPICIOUS_WRMSSE_BELOW: 0.52` in
`cfg/workflow_m5_full.yaml` raises the warning.

---

## Reconciliation

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif', 'flowchart': {'htmlLabels': false, 'padding': 16, 'nodeSpacing': 60, 'rankSpacing': 70, 'useMaxWidth': true}}}%%
flowchart TD
    Y[("base forecasts yhat<br/>42,840 x 28")] --> P{"P · mapping matrix"}
    P -->|BottomUp| P1["P selects bottom rows<br/>MEASURED: exact no-op"]
    P -->|"TopDown(fp)"| P2["P is a proportion vector<br/>REFUSED: needs a tree"]
    P -->|MiddleOut| P3["anchor at L9<br/>REFUSED: needs a tree"]
    P -->|"MinT(ols)"| P4["P = (S'W^-1 S)^-1<br/>S'W^-1<br/>W = I"]
    P -->|"MinT(wls_struct)"| P5["W = diag(structural)"]
    P -->|"MinT(wls_var)"| P6["W = diag(residual var)"]
    P -->|"MinT(shrink)"| P7["W = shrunk covariance<br/>42,840^2 float64<br/>= 14.7 GB"]
    P2:::wall
    P3:::wall
    P7:::wall
    P1 & P4 & P5 & P6 --> S[["S · summing matrix<br/>sparse, 365,880 nnz"]]
    S --> T[("coherent ytilde =<br/>S P yhat")]
    T --> A["assert ||S·ytilde_b -<br/>ytilde_a||inf < 1e-6<br/>at RUNTIME,<br/>every model x method"]
    A:::ok
    classDef wall fill:#7a1f1f,color:#fff
    classDef ok fill:#14532d,color:#fff
```

Every method is the same algebra with a different `W`; the three red nodes are the ones that do
not survive contact with this dataset. `TopDown` and `MiddleOut` are refused outright because
M5 is grouped rather than hierarchical, and `MinT(shrink)` needs a dense 42,840² float64
covariance, requiring **14.7 GB before factorisation** against a 20 GB ceiling, estimated from a
28-column residual sample. The coherence assertion runs in production code for every
combination, not only in tests.

### Table 3: Reconciliation effect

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

<img src="reports/figures/reconciliation_delta.png" width="820" alt="Every runnable direct LightGBM reconciler has a recorded zero coherence residual, while none improves holdout WRMSSE.">

<sub>This pairs the holdout WRMSSE delta with the recorded maximum coherence residual for all four
runnable methods on the Table 3 base model. Every residual is `0.0e+00` at the stored artifact
precision, while every accuracy delta is at or above the unreconciled reference.
**What this does not support:** the base residual before reconciliation was not recorded, and this repository did
not produce independent aggregate-level forecasts whose additivity could be tested.</sub>

<img src="reports/figures/reconciliation_by_level.png" width="820" alt="MinT OLS adds its largest direct LightGBM holdout RMSSE increase at the item by store level, while BottomUp and structural WLS are exact no-ops.">

<sub>This shows each valid direct LightGBM holdout per-level RMSSE delta against the unreconciled
base. `BottomUp` and `MinT(wls_struct)` overlap at zero; `MinT(ols)` adds its largest error at
item by store, and `MinT(wls_var)` raises the headline score. **What this does not support:**
reconciled fold spread is not available because the saved reconciled arrays were not retained;
legacy fold rows marked `NOT RECOMPUTABLE` are deliberately excluded.</sub>

---

## Configuration

Zero hyperparameters live in Python; `make verify` greps for them.

| File | Owns | Rate of change |
|---|---|---|
| `cfg/workflow_m5_full.yaml` | DATA / HIERARCHY / BACKTEST / FEATURES / MODEL / RECONCILIATION / RESULTS / SEED | per experiment |
| `cfg/workflow_synthetic.yaml` | identical **shape**, points at committed `data/synthetic/`; offline CI/quickstart | rarely |
| `cfg/workflow_m5_sample.yaml` | identical **shape**, points at local-only `data/sample/` | rarely |
| `cfg/hierarchy_m5.yaml` | the 12 levels, declared as **data** | never |
| `cfg/hp_lightgbm.json` | LightGBM grid (dict-of-lists, cross-producted at runtime) | per tuning run |
| `cfg/hp_classical.json` | TSB smoothing parameters | rarely |
| `cfg/model_registry.yaml` | Deep model identity, library, training config, and Optuna spaces | per bakeoff |
| `cfg/deep_best.json` | Generated full resolved parameters for each search winner | per search |
| `cfg/schema.py` | Pydantic validation: a typo fails at **load**, not hour 2 | with the schema |

<details>
<summary>Example: the hierarchy is data, including the key order</summary>

```yaml
  - level: 11
    name: State x Item
    keys: [state_id, item_id]     # state FIRST: matches the official file
    n_series: 9147
```

Level 11 is keyed `(state_id, item_id)` in `weights_evaluation.csv`: state first, the reverse
of what "Item × State" suggests. The wrong order misaligns 9,147 series while still producing a
plausible-looking score. Declaring it as data keeps the key order in configuration, and
`tests/test_config.py` pins it.
</details>

---

## Compute & cost

### Table 4: Compute, memory and cost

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

No paid API is used anywhere in this project, so the USD column reads `$0.00` in every row.

---

## Reproducibility

- **Seed `1337`**, threaded through NumPy, `random` and LightGBM from a single top-level `SEED`.
- **`uv.lock` committed.** `uv sync --locked` gives the exact resolution: duckdb 1.5.5,
  polars 1.43.0, statsforecast 2.1.1, hierarchicalforecast 1.5.1, lightgbm 4.7.0, torch 2.13.0
  on CPython 3.12.13.
- **`runs/run_N/run_meta.json`** per run: git SHA, dirty flag, UTC timestamp, resolved config,
  library versions, platform, CPU count, RAM, accelerator.
- **Byte-identical re-runs.** Two cold `make backtest` runs at seed 1337 on the same commit
  produce byte-identical `reports/metrics.jsonl` (verified with `diff -q`). Wall-clock
  measurements live in a *separate* `reports/compute.jsonl` because a timing cannot be
  byte-reproducible.
- **The published numbers are CPU.** MPS exists on the development machine, but Linux containers
  have no MPS, so a locally-MPS-trained model and a container-trained model are different runs.
  The device label distinguishes them.

---

## Testing

```bash
uv run make test          # full suite
uv run make test-fast     # skip the tests needing the full M5 panel
uv run make verify        # lint + strict types + tests + table and figure drift gates
```

`mypy --strict` is green on `hierarchy/`, `metrics/`, `reconciliation/` and
`models/protocols.py`. `ruff` runs with `F401` and `ERA001` enabled and passes with zero
undocumented suppressions. Tests mirror the source tree. Selected tests:

| Test | Asserts |
|---|---|
| `hierarchy/test_weights.py` | all 42,840 weights match the official file, `max abs diff < 1e-6`; **plus negative controls** that the wrong file and the wrong window both fail |
| `hierarchy/test_summing_matrix.py` | `S` is sparse, `nnz == 365,880`, data < 10 MB, and `validate_s` **rejects** a densified matrix |
| `hierarchy/test_aggregate.py` | aggregation is exact **integer** equality, and refuses float input outright |
| `metrics/test_scaling.py` | the launch mask, **including** that removing it changes the answer 10.89× |
| `metrics/test_wrmsse.py` | a 3-series hierarchy whose WRMSSE is worked out by hand in the docstring |
| `features/test_leakage.py` | spike every post-cutoff day to 10⁶ at all 5 cutoffs → every feature column bit-identical; **plus a control proving the detector bites** |
| `models/test_protocol_conformance.py` | every registered model satisfies the Protocol; an unknown name raises `KeyError` listing what exists |
| `datasets/test_folds.py` | `max(train) < min(test)` for all 5 splits; and greps `folds.py` to prove it imports no data library at all |

CI runs lint + types + tests on `{ubuntu, macos-14, windows} × {3.12, 3.13}`, the synthetic
smoke pipeline, a Docker build, repo-hygiene checks, and `scripts/verify_fresh_clone.sh`.
The local `make verify` gate also renders all five published figures to a temporary directory and
rejects missing, changed, or untracked images.

---

## Limitations & Future Work

- **Single retailer, single 5.4-year window, US-only.** No cross-retailer or cross-country
  validation. Nothing here shows the ranking transfers.
- **Point forecasts only.** No prediction intervals, so **no service-level or safety-stock claim
  can be made from these numbers.** Weighted scaled pinball loss over the nine M5 quantiles is
  the next step.
- **The holdout is the M5 private-leaderboard window, which the community has collectively
  seen.** Our score is *comparable* to that leaderboard but is **not** an out-of-time result
  relative to the literature.
- **`MinT(shrink)` did not run on the full hierarchy.** The full-hierarchy shrinkage estimate is
  therefore **unmeasured, not shown to be worse**, a different claim. The reduced-hierarchy
  fallback (levels 1/2/3/9 = 84 series) is configured but was not run.
- **Reconciliation residuals come from a 28-column window:** the preceding fold's
  out-of-sample errors. That is thin for a variance estimate. A next step is to concatenate
  several preceding folds.
- **No pre-reconciliation coherence residual was retained.** Base forecasts were produced at the
  bottom level and aggregated through `S`; independent aggregate-level forecasting was not
  implemented. The figures therefore do not claim that naive independent forecasts broke
  additivity.
- **No hyperparameter search beyond the committed grids** in `cfg/hp_*.json`. A larger budget
  would move the GBM number and would very likely not change the ranking conclusion.
- **`AutoETS` has no measured full-panel metrics.** Its table row states that the stage was skipped
  after a timing probe exceeded the stage budget; no extrapolated full-panel runtime is published.
- **Price rank within department is not implemented.** `features/prices.py` ships price level,
  momentum and weeks-since-change; the within-department rank over a 47.7 M-row daily price
  table costs more than the feature is worth at this budget.
- **No neural row.** The N-HiTS stage and the MPS-vs-CPU benchmark are not implemented; the
  cell carries that reason instead of an estimate. See [`docs/PROGRESS.md`](docs/PROGRESS.md).

---

## Data

M5 / Walmart daily unit sales, 2011-01-29 → 2016-06-19, obtained from the **ungated** Nixtla
GitHub mirror; no Kaggle account, no DUA, no API key. Archive SHA-256
`cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774`, asserted on every download.

⚠️ **The M5 data is © Walmart and is NOT redistributable.** The extracted CSVs and the derived
full Parquet panel are both gitignored; a derived work of non-redistributable data is still
non-redistributable. The M5-derived `data/sample/` fixture is also local-only and ignored; rebuild
it with `make data && make sample`.

The committed offline fixture is `data/synthetic/`, generated solely by
`scripts/make_synthetic_retail.py` at seed 1337. It contains no M5 rows, is freely
redistributable, and exists so tests, CI, the fresh-clone verifier, and the quickstart run without
network access. Its metrics are labelled `synthetic` and refused by the results renderer.

Cite the source, not this repo: Makridakis, Spiliotis & Assimakopoulos, *"The M5 competition:
Background, organization, and implementation"*, **International Journal of Forecasting**, 2022.

**Full provenance, column dictionary and gotchas: [`data/README.md`](data/README.md)**

---

## License

[MIT](LICENSE): **code only.** The grant does not extend to the M5 dataset, which remains
© Walmart under the M5 competition terms.

---

## Author

**Armando Gonzalez, AI/ML Engineer, M.S. in Data Science and AI**

<sub>Zero cloud spend. All numbers produced locally on an M-series MacBook Pro (32 GB). The cost
column exists because it should always exist.</sub>
