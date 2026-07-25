# Hierarchical Demand Forecasting — coherent forecasts across Walmart's 12-level M5 hierarchy

[![CI](https://github.com/armandogonzalez/Hierarchical-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![docs-drift](https://github.com/armandogonzalez/Hierarchical-Demand-Forecasting/actions/workflows/docs-drift.yml/badge.svg)](.github/workflows/docs-drift.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A forecasting benchmark over the full **12-level, 42,840-series M5/Walmart hierarchy** that
reimplements the competition's own WRMSSE metric from scratch and *proves it correct* before
training anything. It produces a ranked leaderboard of baseline, intermittent-demand and
gradient-boosted models scored on the exact M5 private-leaderboard window, with every
reconciled forecast checked for coherence at runtime.

The tension that motivated it: a demand planner needs forecasts that **add up** — the sum of
item×store forecasts has to equal the store forecast has to equal the national total — but
every technique for enforcing that adds-up property also *changes* the numbers.

**Do coherent hierarchical forecasts beat independent per-level forecasts on real intermittent retail demand — and does forcing coherence cost accuracy?**

Method: forecast at the bottom level (30,490 item×store series), aggregate through a sparse
summing matrix, then apply the reconciler family and score all twelve levels with a
weight-verified WRMSSE across four rolling origins plus the leaderboard-comparable holdout.
**The finding: a global LightGBM with a Tweedie objective wins decisively, and reconciliation is
a measured no-op — a bottom-level model aggregated through `S` is already coherent, so there is
nothing left for a reconciler to fix.**

| | |
|---|---|
| **Focus** | Hierarchical forecast reconciliation · intermittent demand · metric verification |
| **Data** | M5 / Walmart — 30,490 series × 1,941 days = 59,181,090 observations, 68.0% zero |
| **Stack** | DuckDB · Polars · scipy.sparse · LightGBM · statsforecast · hierarchicalforecast |
| **Output** | `reports/metrics.jsonl` — the single source of every number below |

📄 **[Read the full results & analysis →](reports/RESULTS.md)**

---

## Key Findings

<!-- TABLE:findings -->
<!-- /TABLE:findings -->

---

## Results

### Table 1 — Headline leaderboard

<!-- TABLE:headline -->
<!-- /TABLE:headline -->

<img src="reports/figures/fold_spread.png" width="820" alt="Holdout WRMSSE versus 4-fold rolling-origin mean and standard deviation for every model, ordered best to worst.">

<sub>Seed `1337`. Reproduce with `make all`. Hardware: Apple Silicon, 10 cores (4P+6E), 32 GB
RAM, macOS 26.5. Every model is CPU (ADR 0007); there is no Metal backend for LightGBM on
macOS arm64. The all-zeros row is the metric's calibration reference. `Peak RSS` is
process-wide, so it includes the ~5 GB scoring context the engine already holds — it is not the
model's own footprint. **For external context only — the M5 Accuracy competition winner scored
≈0.520 WRMSSE on this identical window. `WARNING: unverified` — see
<https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard>. That number was not
produced by this repository.**</sub>

<img src="reports/figures/results_by_level.png" width="820" alt="Per-level weighted RMSSE across all twelve M5 aggregation levels, one line per model.">

<sub>Aggregate levels are easier than the bottom level for every model — noise averages out.
That is exactly why WRMSSE takes the **unweighted mean over levels**: it stops a model from
buying a good headline with level-1 accuracy alone.</sub>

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
flowchart LR
    Z[("m5.zip · 48 MB<br/>sha256-verified")] -->|00_prepare_data| L[("data/interim/sales_long.parquet<br/>59,181,090 rows · int16 y")]
    Z -->|00_prepare_data| H[("holdout_long.parquet<br/>d_1942..d_1969<br/>SEPARATE FILE")]
    L -->|01_build_hierarchy| S[["S sparse<br/>42,840 x 30,490<br/>365,880 nnz"]]
    L -->|01_build_hierarchy| W[["weights · 42,840<br/>sum=1.0 per level<br/>parity 5.0e-13"]]
    S --> B
    L -->|"02 baselines<br/>02 classical<br/>03 gbm"| B[("runs/run_N/forecasts/base")]
    B -->|05_reconcile| C[("coherent forecasts<br/>assert ||S y_b - y_a||inf < 1e-6")]
    W --> E
    H --> E
    C -->|06 evaluate| E[("reports/metrics.jsonl")]
    E -->|"CI-verified,<br/>never hand-typed"| R["README.md tables"]
    E --> F["reports/figures/"]
    W:::ok
    H:::sep
    classDef ok fill:#14532d,color:#fff
    classDef sep fill:#7a1f1f,color:#fff
```

The key design decision is the **red node**: the holdout actuals for `d_1942…d_1969` live in a
physically separate Parquet file that only the evaluator opens, so a feature builder *cannot*
read them — rather than merely being trusted not to. The second is that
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
    L11["L11 · State x Item · 9,147"]
    L12["L12 · Item x Store · 30,490<br/>68.0% zeros · 44.1% launch mid-panel"]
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
nested under `L3 Store`. This is a **grouped** hierarchy, not a tree — no bottom series has a
unique parent. That single structural fact is why top-down and middle-out reconciliation are
mathematically inapplicable here
([ADR 0014](docs/adr/0014-m5-is-a-grouped-not-hierarchical-structure.md)), and why every strong
M5 solution forecasts at the bottom and aggregates upward.

### Table 2 — Per-level WRMSSE decomposition

<!-- TABLE:per_level -->
<!-- /TABLE:per_level -->

---

## Repository Structure

<!-- TABLE:tree -->
<!-- /TABLE:tree -->

---

## Quickstart

```bash
# 1. Environment. Exact resolution from the committed lockfile.
uv sync --locked
brew install libomp          # macOS only — the lightgbm arm64 wheel needs it (ADR 0008)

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

### `00_prepare_data.py` — CSV → columnar Parquet

Unpivots the 30,490 × 1,941 wide sales matrix in DuckDB, which spills to disk past its
`memory_limit` instead of OOMing. Polars is eager by default and would OOM where DuckDB spills.

#### Output
`data/interim/sales_long.parquet` — `unique_id` (dict), `d` (int16), `y` (int16), **59,181,090
rows**; plus `items.parquet` (30,490), `calendar.parquet` (1,969), `prices_daily.parquet`
(47,735,397) and `holdout_long.parquet` (853,720 — a separate file on purpose).

#### Usage
```bash
uv run python 00_prepare_data.py -c cfg/workflow_m5_full.yaml
```

### `01_build_hierarchy.py` — the summing matrix, the weights, and the parity gate

**Nothing downstream is meaningful until this prints `WEIGHT PARITY: PASS`.** Builds `S` as a
sparse 42,840 × 30,490 CSR with exactly 365,880 non-zeros, recomputes all 42,840 official
dollar-sales weights from `sales × sell_price` over `d_1914…d_1941`, and joins them against
Walmart's `weights_evaluation.csv` on `(Level_id, Agg_Level_1, Agg_Level_2)` — never
positionally.

#### Output
`data/processed/weights.parquet`, `data/processed/summing_matrix.npz`, and the 12-level table
with per-level weight sums on stdout.

#### Usage
```bash
uv run python 01_build_hierarchy.py -c cfg/workflow_m5_full.yaml --verify-aggregation
```

### `02_backtest_baselines.py` — rolling-origin backtest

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

### `03_train_gbm.py` — global LightGBM, Tweedie objective

One model over all 30,490 series on a 6,829,760 × 30 float32 design matrix, in both direct and
recursive multi-step variants. **Must run in its own process** — torch and LightGBM in one
interpreter is a measured SIGSEGV
([ADR 0012](docs/adr/0012-torch-and-lightgbm-must-not-share-a-process.md)).

#### Output
Two extra model rows per fold, plus `reports/figures/gbm_vs_baseline_by_level.png`.

#### Usage
```bash
uv run python 03_train_gbm.py -c cfg/workflow_m5_full.yaml -p cfg/hp_lightgbm.json
```

### `05_reconcile.py` — coherence across all 12 levels

#### Output
`reports/reconciliation.jsonl` — one row per (model, reconciler, fold) with the measured
coherence residual, solve time, peak RSS and signed Δ WRMSSE.

#### Usage
```bash
uv run python 05_reconcile.py -c cfg/workflow_m5_full.yaml
```

---

## The metric

```mermaid
flowchart TD
    A[("train sales · per series")] --> B["find FIRST NON-ZERO sale"]
    B --> C["scale denominator =<br/>mean squared 1-step diff<br/>over POST-LAUNCH TRAIN DAYS ONLY"]
    C:::danger
    A2[("last 28 train days<br/>d_1914..d_1941<br/>x sell_price")] --> D["dollar sales<br/>3,900,976.02"]
    D --> E["per-level normalised weights<br/>sum = 1.0 per level"]
    C --> F["per-series RMSSE"]
    F --> G["weighted sum WITHIN level"]
    E --> G
    G --> H["UNWEIGHTED MEAN over 12 levels<br/>= WRMSSE"]
    E -.-> V["VERIFIED: max |our weight -<br/>weights_evaluation.csv| = 5.0e-13<br/>over all 42,840 rows"]
    V:::ok
    classDef danger fill:#7a1f1f,color:#fff,stroke-width:3px
    classDef ok fill:#14532d,color:#fff
```

The **red node is the bug everyone ships.** 13,435 of 30,490 series (44.1%) sold nothing in
their first 365 days, so a denominator computed over the whole history averages in hundreds of
zero differences. `tests/metrics/test_scaling.py` builds a synthetic series with 365 leading
zeros and asserts both that the mask gives `29/3` **and** that omitting it gives `30/368` — a
**10.89× inflation** of that series' RMSSE. A mask that does not change the answer is
decoration, so the test proves it is load-bearing.

The **green node is the claim this repo rests on:** the recomputed weights agree with Walmart's
published file to `max |Δ| = 5.0e-13` across all 42,840 rows, and each level sums to
`1.000000000`. That per-level sum is *what makes* WRMSSE the unweighted mean of twelve scores
rather than something that merely resembles it.

Two negative controls guard the gate: `weights_validation.csv` **fails** parity, and so does
the `d_1886…d_1913` window (3,748,180.05 dollars instead of 3,900,976.02). A parity test that
can only pass proves nothing.

**Leakage tripwire.** If the holdout WRMSSE lands materially below ≈0.52, the default
assumption is a bug, not a triumph — features reading past the cutoff, the wrong weights file,
or scoring against the training tail. `SUSPICIOUS_WRMSSE_BELOW: 0.52` in
`cfg/workflow_m5_full.yaml` exists to make that loud.

---

## Reconciliation

```mermaid
flowchart LR
    Y[("base forecasts yhat<br/>42,840 x 28")] --> P{"P · mapping matrix"}
    P -->|BottomUp| P1["P selects bottom rows<br/>MEASURED: exact no-op"]
    P -->|"TopDown(fp)"| P2["P is a proportion vector<br/>REFUSED: needs a tree"]
    P -->|MiddleOut| P3["anchor at L9<br/>REFUSED: needs a tree"]
    P -->|"MinT(ols)"| P4["P = (S'W^-1 S)^-1 S'W^-1<br/>W = I"]
    P -->|"MinT(wls_struct)"| P5["W = diag(structural)"]
    P -->|"MinT(wls_var)"| P6["W = diag(residual var)"]
    P -->|"MinT(shrink)"| P7["W = shrunk covariance<br/>42,840^2 float64 = 14.7 GB"]
    P2:::wall
    P3:::wall
    P7:::wall
    P1 & P4 & P5 & P6 --> S[["S · summing matrix<br/>sparse, 365,880 nnz"]]
    S --> T[("coherent ytilde = S P yhat")]
    T --> A["assert ||S·ytilde_b - ytilde_a||inf < 1e-6<br/>at RUNTIME, every model x method"]
    A:::ok
    classDef wall fill:#7a1f1f,color:#fff
    classDef ok fill:#14532d,color:#fff
```

Every method is the same algebra with a different `W`; the three red nodes are the ones that do
not survive contact with this dataset. `TopDown` and `MiddleOut` are refused outright because
M5 is grouped rather than hierarchical, and `MinT(shrink)` needs a dense 42,840² float64
covariance — **14.7 GB before factorisation**, against a 20 GB ceiling, estimated from a
28-column residual sample. The coherence assertion runs in production code for every
combination, not only in tests.

### Table 3 — Reconciliation effect

<!-- TABLE:reconciliation -->
<!-- /TABLE:reconciliation -->

<img src="reports/figures/reconciliation_delta.png" width="700" alt="Signed change in WRMSSE for each reconciliation method relative to the unreconciled base forecast; the bars are essentially zero.">

---

## Configuration

Zero hyperparameters live in Python — `make verify` greps for them.

| File | Owns | Rate of change |
|---|---|---|
| `cfg/workflow_m5_full.yaml` | DATA / HIERARCHY / BACKTEST / FEATURES / MODEL / RECONCILIATION / RESULTS / SEED | per experiment |
| `cfg/workflow_synthetic.yaml` | identical **shape**, points at committed `data/synthetic/`; offline CI/quickstart | rarely |
| `cfg/workflow_m5_sample.yaml` | identical **shape**, points at local-only `data/sample/` | rarely |
| `cfg/hierarchy_m5.yaml` | the 12 levels, declared as **data** | never |
| `cfg/hp_lightgbm.json` | LightGBM grid (dict-of-lists, cross-producted at runtime) | per tuning run |
| `cfg/hp_classical.json` | TSB smoothing parameters | rarely |
| `cfg/hp_nhits.json` | N-HiTS grid | per tuning run |
| `cfg/schema.py` | Pydantic validation — a typo fails at **load**, not hour 2 | with the schema |

<details>
<summary>Example: the hierarchy is data, including the gotcha</summary>

```yaml
  - level: 11
    name: State x Item
    keys: [state_id, item_id]     # state FIRST -- matches the official file
    n_series: 9147
```

Level 11 is keyed `(state_id, item_id)` in `weights_evaluation.csv` — state first, the reverse
of what "Item × State" suggests. The wrong order misaligns 9,147 series while still producing a
plausible-looking score. Declaring it as data means it cannot be re-litigated in code, and
`tests/test_config.py` pins it.
</details>

---

## Compute & cost

### Table 4 — Compute, memory and cost

<!-- TABLE:compute -->
<!-- /TABLE:compute -->

No LLM and no paid API is used anywhere in this project, so the USD column reads `$0.00` in
every row — by construction, not by discount.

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
  measurements live in a *separate* `reports/compute.jsonl` precisely because a timing cannot be
  byte-reproducible — pretending otherwise would make the guarantee a lie
  ([ADR 0009](docs/adr/0009-results-tables-are-generated-not-typed.md)).
- **The published numbers are CPU.** MPS exists on the development machine, but Linux containers
  have no MPS, so a locally-MPS-trained model and a container-trained model are different runs.
  Shipping both without saying which is which would defeat the point
  ([ADR 0007](docs/adr/0007-cpu-pinned-in-docker-and-ci-mps-only-locally.md)).

---

## Testing

```bash
uv run make test          # full suite
uv run make test-fast     # skip the tests needing the full M5 panel
uv run make verify        # lint + mypy --strict + tests + the anti-fabrication gate
```

`mypy --strict` is green on `hierarchy/`, `metrics/`, `reconciliation/` and
`models/protocols.py`. `ruff` runs with `F401` and `ERA001` enabled and passes with zero
undocumented suppressions. Tests mirror the source tree; the ones that matter:

| Test | Asserts |
|---|---|
| `hierarchy/test_weights.py` | all 42,840 weights match the official file, `max abs diff < 1e-6`; **plus negative controls** that the wrong file and the wrong window both fail |
| `hierarchy/test_summing_matrix.py` | `S` is sparse, `nnz == 365,880`, data < 10 MB, and `validate_s` **rejects** a densified matrix |
| `hierarchy/test_aggregate.py` | aggregation is exact **integer** equality, and refuses float input outright |
| `metrics/test_scaling.py` | the launch mask — **and** that removing it changes the answer 10.89× |
| `metrics/test_wrmsse.py` | a 3-series hierarchy whose WRMSSE is worked out by hand in the docstring |
| `features/test_leakage.py` | spike every post-cutoff day to 10⁶ at all 5 cutoffs → every feature column bit-identical; **plus a control proving the detector bites** |
| `models/test_protocol_conformance.py` | every registered model satisfies the Protocol; an unknown name raises `KeyError` listing what exists |
| `datasets/test_folds.py` | `max(train) < min(test)` for all 5 splits; and greps `folds.py` to prove it imports no data library at all |

CI runs lint + types + tests on `{ubuntu, macos-14, windows} × {3.12, 3.13}`, the sample smoke
pipeline, a Docker build, repo-hygiene checks, and `scripts/verify_fresh_clone.sh`.

---

## Limitations & Future Work

- **Single retailer, single 5.4-year window, US-only.** No cross-retailer or cross-country
  validation. Nothing here shows the ranking transfers.
- **Point forecasts only.** No prediction intervals, so **no service-level or safety-stock claim
  can be made from these numbers.** Weighted scaled pinball loss over the nine M5 quantiles is
  the obvious next step.
- **The holdout is the M5 private-leaderboard window, which the community has collectively
  seen.** Our score is *comparable* to that leaderboard but is **not** an out-of-time result
  relative to the literature.
- **`MinT(shrink)` did not run on the full hierarchy.** The full-hierarchy shrinkage estimate is
  therefore **unmeasured, not shown to be worse** — a different claim
  ([ADR 0005](docs/adr/0005-mint-shrink-memory-ceiling-and-reduced-hierarchy-fallback.md)). The
  reduced-hierarchy fallback (levels 1/2/3/9 = 84 series) is configured but was not run.
- **Reconciliation residuals come from a 28-column window** — the preceding fold's
  out-of-sample errors
  ([ADR 0013](docs/adr/0013-reconciliation-residuals-come-from-the-preceding-fold.md)). That is
  thin for a variance estimate. Widening it by concatenating several preceding folds is the
  obvious improvement.
- **No hyperparameter search beyond the committed grids** in `cfg/hp_*.json`. A larger budget
  would move the GBM number and would very likely not change the ranking conclusion.
- **`AutoETS` is not in the table.** Measured at 349 s per 1,000 series, it needs ≈2.9 h for all
  30,490 — 7× the 25-minute stage budget. Published as a measured wall rather than dropped
  silently.
- **Price rank within department is not implemented.** `features/prices.py` ships price level,
  momentum and weeks-since-change; the within-department rank over a 47.7 M-row daily price
  table costs more than the feature is worth at this budget. Said out loud rather than
  documented as four features and shipped as three.
- **No neural row.** Slice 6 (N-HiTS plus an honest MPS-vs-CPU benchmark) was not reached — see
  [`docs/PROGRESS.md`](docs/PROGRESS.md).

---

## Data

M5 / Walmart daily unit sales, 2011-01-29 → 2016-06-19, obtained from the **ungated** Nixtla
GitHub mirror — no Kaggle account, no DUA, no API key. Archive SHA-256
`cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774`, asserted on every download.

⚠️ **The M5 data is © Walmart and is NOT redistributable.** The extracted CSVs and the derived
full Parquet panel are both gitignored — a derived work of non-redistributable data is still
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

[MIT](LICENSE) — **code only.** The grant does not extend to the M5 dataset, which remains
© Walmart under the M5 competition terms.

---

## Author

**Armando Gonzalez**

<sub>Zero cloud spend. All numbers produced locally on an M-series MacBook Pro (32 GB). The cost
column exists because it should always exist.</sub>
