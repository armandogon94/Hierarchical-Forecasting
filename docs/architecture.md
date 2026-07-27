# Architecture

All six diagrams, each with the design decision it encodes. Sources live in
[`docs/diagrams/`](diagrams/) as `.mmd` files and render natively on GitHub.

A diagram with no rationale is decoration, so every one below is followed by the reason it
looks the way it does.

---

## 1. The pipeline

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
    C -->|06 evaluate| E[("reports/metrics.jsonl")]
    E -->|"CI-verified,<br/>never hand-typed"| R["README.md tables"]
    E --> F["reports/figures/"]
    W:::ok
    H:::sep
    classDef ok fill:#14532d,color:#fff
    classDef sep fill:#7a1f1f,color:#fff
```

**The decision this encodes:** leak safety is *structural*, not procedural. The holdout actuals
(red) are written to a different Parquet file from the training panel, and only the evaluator
ever opens it — so a feature builder cannot read the future even by mistake. Everything
converges on `reports/metrics.jsonl`, which is the single input to every published table, so a
hand-typed number cannot survive `make report`.

---

## 2. The 12-level hierarchy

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

**42,840 series across 12 levels.**

**The decision this encodes:** the levels are declared as *data* in `cfg/hierarchy_m5.yaml`, not
as code, because their key ORDER is load-bearing and non-obvious — Level 11 is
`(state_id, item_id)`, state first, matching the official weights file and not the level's
English name. The diagram also shows why this is a **grouped** rather than hierarchical
structure: `L10 Item` crosses `L3 Store`, and `L6 State×Category` is not nested under `L3`. No
node has a unique parent, which is what rules out top-down and middle-out entirely
([ADR 0014](adr/0014-m5-is-a-grouped-not-hierarchical-structure.md)).

---

## 3. The backtest splits

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif'}}%%
gantt
    title Rolling-origin folds + the leaderboard-comparable holdout (d_1 .. d_1969)
    dateFormat X
    axisFormat d_%s
    section Fold 1
    train d_1..d_1829      :0, 1829
    test  d_1830..d_1857   :1829, 28
    section Fold 2
    train d_1..d_1857      :0, 1857
    test  d_1858..d_1885   :1857, 28
    section Fold 3
    train d_1..d_1885      :0, 1885
    test  d_1886..d_1913   :1885, 28
    section Fold 4
    train d_1..d_1913      :0, 1913
    test  d_1914..d_1941   :1913, 28
    section Holdout (M5 private LB window)
    train d_1..d_1941      :0, 1941
    test  d_1942..d_1969   :crit, 1941, 28
```

**The decision this encodes:** it answers "how do I know you didn't leak?" before the question
is asked. Every test bar starts where its own train bar ends, and the holdout (red) is disjoint
from all four rolling test windows. `datasets/folds.py` produces this and contains **index math
only** — it imports no data library at all, and a test greps the file to keep it that way. That
is *why* it cannot leak: there is nothing in it to leak.

---

## 4. The metric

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

**The decision this encodes:** the metric is *verified*, not assumed. The red node is the
denominator, which is the bug everyone ships — 44.1% of series launch mid-panel, and including
their pre-launch zeros deflates the denominator and inflates every RMSSE. The green node is the
evidence: 42,840 recomputed weights agreeing with Walmart's published file to `5.0e-13`. That
parity is what licenses the *unweighted* mean at the bottom of the diagram, because it confirms
weights sum to 1.0 within each level.

---

## 5. The reconciliation algebra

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

**The decision this encodes:** every method is the same algebra with a different `W`, so the
adapters share one Protocol and the differences are visible at a glance. The three red nodes are
the ones that do not survive contact with this dataset, each for a documented reason rather than
an unexplained gap. The green node is a **runtime** assertion in production code, not a test:
a reconciler that silently returns incoherent output is worse than one that raises, because the
score still comes out and it looks fine.

---

## 6. The model registry

```mermaid
%%{init: {'htmlLabels': false, 'fontFamily': 'arial, helvetica, sans-serif'}}%%
classDiagram
    class Forecaster {
        <<Protocol>>
        +str name
        +str device
        +fit(y_train, cutoff)
        +predict(h) ndarray
    }
    class Reconciler {
        <<Protocol>>
        +str name
        +reconcile(base_all, residuals) ndarray
    }
    class BacktestEngine {
        +run(folds, models, reconcilers)
    }
    Forecaster <|.. AllZeros
    Forecaster <|.. Naive
    Forecaster <|.. SeasonalNaive
    Forecaster <|.. CrostonClassic
    Forecaster <|.. CrostonSBA
    Forecaster <|.. ADIDA
    Forecaster <|.. IMAPA
    Forecaster <|.. TSB
    Forecaster <|.. LightGBMDirect
    Forecaster <|.. LightGBMRecursive
    Reconciler <|.. BottomUpReference
    Reconciler <|.. MinTraceAdapter
    BacktestEngine ..> Forecaster
    BacktestEngine ..> Reconciler
```

**The decision this encodes:** the engine is polymorphic over every forecaster and never learns
which concrete class it holds. That single abstraction is what lets one table rank a five-line
seasonal naive against a 6.8 M-row gradient-boosted model on identical folds with an identical
metric — the highest-leverage design choice in the repo. Note also what is *absent*: `models/`
never imports from `reconciliation/` or `metrics/`. The engine composes them, and a test greps
the package to enforce it.

---

## Layout invariants

These are enforced by tests, not conventions you may bend:

| Invariant | Enforced by |
|---|---|
| `models/` never imports `reconciliation/` or `metrics/` | `tests/models/test_protocol_conformance.py` greps the package |
| `metrics/` never reads a file — it takes arrays and returns numbers | module has no I/O import |
| `datasets/folds.py` never touches data | `tests/datasets/test_folds.py` greps for `polars`/`duckdb`/`numpy`/`scan_` |
| The summing matrix is never densified | `validate_s()` raises; a test passes it `.toarray()` |
| Zero hyperparameters in Python | `make verify` greps `models/` and `features/` |
| No `print()` in a library module | `ruff` `T20`, with per-file exceptions only for modules owning a `main()` |
| One numerical framework per process | `models/gbm.py` raises `OpenMPConflictError` if torch is loaded ([ADR 0012](adr/0012-torch-and-lightgbm-must-not-share-a-process.md)) |

## Data flow, in one paragraph

`scripts/download_data.py` fetches a checksummed 48 MB archive.
`datasets/prepare.py` unpivots it in DuckDB into `sales_long.parquet` (59,181,090 rows) plus
dimension, calendar and price tables, sending the holdout actuals to a separate file.
`hierarchy/` turns `cfg/hierarchy_m5.yaml` into a canonical 42,840-row series index, builds the
sparse `S`, recomputes the official weights and **blocks the pipeline** unless they match
Walmart's file. `backtest/engine.py` walks the folds; for each it builds a `ScoringContext`
(scales, weights, actuals) once, then asks each registered model to `fit` and `predict` at the
bottom level, aggregates through `S`, scores, and appends JSONL. `reconciliation/run.py` reloads
the saved base forecasts, applies each reconciler under a memory guard, asserts coherence at
runtime and records every outcome — including the refusals. `scripts/check_results_table.py`
renders every table from the resulting JSONL, and CI fails if what is committed differs.
