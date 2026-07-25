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

- **`WRMSSE holdout`** — train `d_1…d_1941`, test `d_1942…d_1969`. This is the *exact* window
  the M5 Accuracy private leaderboard was scored on.
- **`WRMSSE 4-fold mean ± std`** — rolling origins at `d_1829 / 1857 / 1885 / 1913`, h=28. Model
  selection happened here and only here.

The holdout was touched once, at the end. No reconciler, hyperparameter or feature window was
chosen using it.

---

## 2. The metric is verified before anything else

This is the part of the project that mattered most, and it is upstream of every score below.

| Check | Result |
|---|---|
| Level cardinalities | `[1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490]` = **42,840**, asserted **per level** |
| Recomputed weights vs `weights_evaluation.csv` | **`max abs diff = 5.000e-13`** over **all 42,840 rows** |
| Recomputed `Dollar_Sales` vs official | `max abs diff = 7.78e-08` |
| Weight sum per level | `1.000000000` for all 12 |
| Weight window | `d_1914…d_1941`, total **3,900,976.02** — matches the official per-level total |
| Summing matrix | sparse CSR 42,840 × 30,490, **`nnz = 365,880`** (= 12 × 30,490), data 1.4 MB |
| Bottom-up aggregation | reproduces the bottom block **exactly** (integer equality) |
| Leakage sentinel | post-cutoff days set to 10⁶ at all 5 cutoffs → **all 30 feature columns bit-identical** |

Three things this gate caught that would otherwise have been silent:

1. **The weight window.** `d_1914…d_1941` gives 3,900,976.02 and matches. The preceding window
   `d_1886…d_1913` gives **3,748,180.05** and does not. Both look equally plausible in code.
2. **Level 11 is keyed `(state_id, item_id)` — state first.** The reverse of what "Item × State"
   suggests. Wrong order misaligns 9,147 series while still producing a plausible score.
3. **`sell_price` must be float64.** At float32 the dollar totals drift by up to 1.7e-02, which
   reads like a real disagreement but is pure representation error.

The parity test carries **negative controls**: using `weights_validation.csv` fails, and so does
the wrong window. A verification that can only ever pass verifies nothing.

---

## 3. Headline leaderboard

<!-- TABLE:headline -->
<!-- /TABLE:headline -->

### Why each model ranked where it did

**`AllZeros` (worst, by a wide margin).** Not a joke row. With 68.0% zeros, predicting zero
everywhere is a genuinely tempting-looking strategy, and its score is the metric's calibration
point: any implementation where all-zeros is *not* clearly worst has an inverted or broken
metric. `scripts/verify_fresh_clone.sh` asserts exactly that.

**`Naive` (last observed day, repeated 28 times).** Loses badly because it inherits one day's
worth of noise — on an intermittent series that day is usually zero, and when it is not, the
value is repeated 28 times.

**`SeasonalNaive(7)` — the real bar.** Repeating the last full week beats every classical
intermittent-demand method here. Weekly seasonality is the dominant structure in retail demand,
and a method that captures it crudely beats methods that model intermittency well but ignore the
day of week entirely.

**The Croston family, ADIDA, IMAPA, TSB — the null result.** These exist precisely for
68%-zero data: they decompose demand into *size* and *interval* and smooth each separately. They
all lose to `SeasonalNaive(7)`, on the holdout and on all four rolling folds. The reason is
visible in the model class: every one of them produces a **flat** forecast across the horizon.
They cannot express "Saturdays are busy", and on this data that costs more than modelling
intermittency gains. This matches the published M5 literature.

**`LightGBM-Tweedie (direct)` — the winner.** A single global model over all 30,490 series with
a Tweedie objective. Three things drive the margin: (a) a **global** model sees 6.8 M training
rows and learns cross-series patterns that a per-series model with 1,941 points cannot; (b) the
**Tweedie** objective (compound Poisson-gamma, a point mass at zero plus a positive continuous
part) matches the actual generating process, where L2 does not; (c) it has access to calendar,
SNAP and price features that no classical method uses.

**`LightGBM-Tweedie (recursive)` — a large, honest loss.** *Same booster, same features*, the
only difference being that it feeds its own prediction back into the history 28 times. On
68%-zero data each step's error becomes the next step's input, and the lag/rolling features
degrade into functions of the model's own output. Reported because the direct-vs-recursive
comparison is a deliverable, not because it flatters anything.

---

## 4. Per-level decomposition

<!-- TABLE:per_level -->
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

## 5. Reconciliation — the headline null result

<!-- TABLE:reconciliation -->
<!-- /TABLE:reconciliation -->

**Reconciliation does not help here, and the reason is structural rather than empirical.**

Our base forecasts are produced at the **bottom level** and aggregated upward through `S`. A
forecast built that way is *already* bottom-up coherent: `S @ yhat_bottom` satisfies every
adding-up constraint by construction. So:

- **`BottomUp` is an exact no-op.** It discards the aggregate rows and re-derives them from the
  bottom — which is precisely how they were made. `reconciliation/bottom_up.py` (our own 30-line
  implementation) and `hierarchicalforecast.BottomUpSparse` agree to **0.0, exactly**, on a
  91-series fixture, which is how we know the two agree about `S`, the row ordering *and* the
  bottom-block identification.
- **`MinTrace` variants can only redistribute existing error.** Given an already-coherent input
  they have no incoherence to remove, so any change they make is a reallocation of error between
  levels rather than a reduction of it. The measured deltas are correspondingly tiny.
- **`TopDown` and `MiddleOut` are mathematically inapplicable.** `hierarchicalforecast` refuses
  them: `Top-down reconciliation requires strictly hierarchical structures.` The M5 12-level
  structure is a **grouped** hierarchy — `Level 10 (Item)` aggregates across all stores, cutting
  across `Level 3 (Store)`; `Level 6 (State × Category)` is not nested under `Level 3`. No
  bottom series has a unique parent, so there is no proportion to disaggregate *by*. See
  [ADR 0014](../docs/adr/0014-m5-is-a-grouped-not-hierarchical-structure.md).
- **`MinT(shrink)` needs a dense 42,840² float64 covariance = 14.7 GB** before factorisation,
  against a 20 GB ceiling, estimated from a 28-column residual sample. See
  [ADR 0005](../docs/adr/0005-mint-shrink-memory-ceiling-and-reduced-hierarchy-fallback.md).

Every reconciled forecast that *did* run satisfies `‖S·ỹ_bottom − ỹ_agg‖∞ < 1e-6`, asserted in
production code at runtime for every model × method combination — not only in tests.

**The answer to the research question is therefore: no, and the "cost of coherence" is zero
here — because coherence was free.** Forecast at the bottom level and aggregate, and you get
coherence for nothing. Reconciliation earns its compute only when base forecasts are produced
*independently at each level*, which is a different architecture from the one that wins.

---

## 6. Null results, stated plainly

This section exists because a null result honestly measured is a legitimate finding, and because
the repo it replaces published a fabricated one.

1. **The entire intermittent-demand family loses to a 7-day seasonal naive.** Croston (Classic,
   SBA, Optimized), ADIDA, IMAPA and TSB were designed for exactly this regime and all of them
   are worse, at every fold and on the holdout. Exact deltas in Table 1.
2. **Reconciliation is a no-op.** `BottomUp` changes nothing at all; the MinTrace variants move
   the score by a negligible amount in either direction. Exact signed deltas in Table 3.
3. **Recursive multi-step is much worse than direct**, with the same booster and the same
   features.
4. **Two of the six requested reconcilers cannot be run on this data at all**, for a
   mathematical reason rather than an engineering one.
5. **`MinT(shrink)` and `AutoETS` were not run**, each with its measured wall (14.7 GB and
   ≈2.9 h respectively). Neither is claimed to be worse — they are **unmeasured**, which is a
   different statement.
6. **No neural row.** Slice 6 was not reached. The cell is empty rather than estimated.

---

## 7. Compute and cost

<!-- TABLE:compute -->
<!-- /TABLE:compute -->

The whole benchmark runs on a laptop with **zero cloud spend**. No LLM and no paid API is used
anywhere, so the USD column is `$0.00` by construction.

One engineering note worth more than the timings: `03_train_gbm.py` initially died with
**exit 139 (SIGSEGV)**, silently and with no traceback. Root cause, reproduced minimally:
importing **torch** before **LightGBM** trains crashes the process, because both link their own
`libomp` and two OpenMP runtimes in one process is a hard crash. `utils/seeding.set_seed()` was
lazily importing torch on every stage. The fix makes torch seeding opt-in and raises a *named*
`OpenMPConflictError` if torch is already loaded — turning a silent segfault into a message that
names the cause. [ADR 0012](../docs/adr/0012-torch-and-lightgbm-must-not-share-a-process.md).

---

## 8. External context

> **`WARNING: unverified`** — the following figure is cited from the competition and was **not**
> produced by this repository.

The M5 Accuracy **final private leaderboard** was scored on exactly `d_1942…d_1969`, the same
window as this project's holdout. The winning WRMSSE was **≈0.520**.

Source: <https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard>
See also: Makridakis, Spiliotis & Assimakopoulos, *"The M5 competition: Background,
organization, and implementation"*, **International Journal of Forecasting** 38(4), 2022,
1325–1336.

This repo's best score is above 0.520, which is the expected and correct outcome for a single
un-tuned configuration against months of competition effort and heavy ensembling. **A score
materially *below* 0.520 would be treated as a leak to audit, not a win to publish** — that is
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
4. **The N-HiTS row plus the MPS-vs-CPU benchmark.** Expected to *lose* to LightGBM — every
   top-5 M5 Accuracy solution used gradient boosting — but the measurement is the deliverable.
5. **`MinT(shrink)` on the reduced 84-series hierarchy.** Already configured; would replace an
   unmeasured cell with a measured one.
6. **Price rank within department.** The one specified feature not implemented.
