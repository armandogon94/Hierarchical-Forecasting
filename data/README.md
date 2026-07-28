# Data: M5 / Walmart

## Provenance

| | |
|---|---|
| **Dataset** | M5 Forecasting: Accuracy (Kaggle competition data) |
| **Obtained from** | `https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip`: the **ungated** Nixtla mirror |
| **Archive SHA-256** | `cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774` |
| **Archive size** | 50,219,189 bytes (47.9 MiB), 8 members, 488,511,649 bytes uncompressed |
| **Credentials required** | **None.** No Kaggle account, no DUA, no API key, no click-through licence |
| **Verified live** | 2026-07-25: HTTP 200, checksum matched byte-for-byte |
| **Coverage** | 2011-01-29 → 2016-06-19 (1,969 days) |

Fetch it with `make data`, which calls `scripts/download_data.py`. That script asserts
the SHA-256 above and raises a **named** `ChecksumMismatchError` on any mismatch, so a
corrupted byte fails at the download rather than as a confusing traceback three stages
later.

## ⚠️ Licence and redistribution

The M5 data is **© Walmart**, released for the M5 competition. It is **not** an
open-content licence and **it is not ours to redistribute.**

- The 466 MB of extracted CSVs are **not committed**.
- The derived full Parquet panel is **not committed either**: a derived work of
  non-redistributable data is still non-redistributable.
- `data/sample/` is a seeded M5 derivation and is therefore **local-only and ignored**.
  Rebuild it with `make data && make sample`; never add it to Git.
- `data/synthetic/` is the only committed fixture. It is generated without reading M5
  or any other dataset and is freely redistributable.
- The MIT `LICENSE` at the repo root covers **code only**.

**Cite the source, not this repo:**

> Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). *The M5 competition:
> Background, organization, and implementation.* International Journal of Forecasting,
> 38(4), 1325–1336.
> Competition page: <https://www.kaggle.com/competitions/m5-forecasting-accuracy>

## The two fixture paths

### Committed offline fixture: `data/synthetic/`

Run `make synthetic` to regenerate it with
`scripts/make_synthetic_retail.py` and `numpy.random.default_rng(1337)`. It contains
200 obviously fake item×store series over 800 days (772 train + 28 holdout) across
three synthetic states, ten stores, three categories, seven departments, and twenty
items. Persistent intermittent demand, staggered launches, weekly seasonality, a slow
trend, and plausible daily prices exercise the same schemas and 12-level hierarchy as
the M5 workflow.

The fixture contains **no M5 rows**, needs no network or credentials, is freely
redistributable, and exists only for tests, CI, quickstart, and fresh-clone verification.
Every run is labelled `dataset: "synthetic"` and `scripts/check_results_table.py`
refuses those rows, so fixture metrics cannot become published M5 results.
`data/synthetic/MANIFEST.json` records the seed, generator, measured shape, file sizes,
and SHA-256 digest of every Parquet file.

### Local M5-derived fixture: `data/sample/`

Run:

```bash
make data
make sample
```

`make data` downloads the ungated Nixtla mirror, verifies the archive SHA-256, and
builds the local columnar panel. `make sample` then runs `scripts/make_sample.py`.
The resulting rows remain © Walmart/M5, are not redistributable, and are ignored by
Git. `make all-sample` remains available for local M5-shaped development after those
two commands.

## 🚩 GOTCHA: this mirror has **no `id` column**

Every M5 notebook on the internet does `df['id']` (e.g. `HOBBIES_1_001_CA_1_evaluation`).
**That column does not exist here.** The sales CSVs begin at `item_id`. Any copy-pasted
Kaggle preprocessing `KeyError`s on line one.

The key is constructed as:

```
unique_id = item_id || '_' || store_id      ->  30,490 unique bottom-level ids
```

…in exactly one place per language: `UNIQUE_ID_SQL` in `datasets/prepare.py` (SQL) and
`unique_id_expr()` in `datasets/panel.py` (Python). `datasets.panel.assert_key_parity()`
then proves the resulting 30,490-element key **set** equals the Level-12 key set of
`weights_evaluation.csv`: set equality, not length equality, because two 30,490-element
sets can have the same size and disagree on every element. That failure mode produces a
plausible-looking but completely meaningless WRMSSE, which is exactly why it is asserted
rather than assumed.

## ⚠️ `weights_evaluation.csv`, never `weights_validation.csv`

Both files exist and both have 42,840 rows. They are computed over **different 28-day
windows**. Using the validation file where the evaluation file belongs yields a
plausible score that is not comparable to anything. `cfg/workflow_m5_full.yaml` pins
`WEIGHTS_FILE: weights_evaluation.csv`, a test asserts it, and a second test asserts
that the validation file *would fail* the parity gate.

**Measured:** the evaluation weights are dollar sales over **`d_1914…d_1941`**: the last
28 training days. Summing `y × sell_price` over that window gives **3,900,976.02**, which
matches the official per-level `Dollar_Sales` total. The preceding window
(`d_1886…d_1913`) gives **3,748,180.05** and does **not** match.

## File inventory (measured)

| File | Bytes | Shape |
|---|---|---|
| `sales_train_evaluation.csv` | 121,168,898 | 30,490 × 1,946 (`item_id,dept_id,cat_id,store_id,state_id` + `d_1…d_1941`) |
| `sales_train_validation.csv` | 119,440,050 | 30,490 × 1,918 (`… d_1…d_1913`) |
| `sales_test_validation.csv` | 2,955,524 | 30,490 × 33 (`… d_1914…d_1941`) |
| `sales_test_evaluation.csv` | 3,260,569 | 30,490 × 33 (`… d_1942…d_1969`) ← **the private-leaderboard target** |
| `sell_prices.csv` | 237,073,689 | 6,841,121 × 4 |
| `calendar.csv` | 112,477 | 1,969 × 13 |
| `weights_validation.csv` | 2,242,706 | 42,840 × 5 |
| `weights_evaluation.csv` | 2,257,736 | 42,840 × 5 |

Note the `d_*` column labels are **absolute in every file**, including
`sales_test_evaluation.csv`, whose columns really are `d_1942…d_1969`. Nothing in this
repo rebases them; `datasets/prepare.py` asserts the range instead, because a silently
rebased holdout scores forecasts against the wrong 28 days.

## Column dictionary

### `sales_train_evaluation.csv` → `data/interim/sales_long.parquet` + `items.parquet`

| Column | dtype | Units | Nullable | Notes |
|---|---|---|---|---|
| `unique_id` | string (dict) | N/A | no | `item_id_store_id`; constructed, not present in the source |
| `item_id` | string | N/A | no | 3,049 distinct, e.g. `HOBBIES_1_001` |
| `dept_id` | string | N/A | no | 7 distinct |
| `cat_id` | string | N/A | no | 3 distinct: `FOODS`, `HOBBIES`, `HOUSEHOLD` |
| `store_id` | string | N/A | no | 10 distinct, e.g. `CA_1` |
| `state_id` | string | N/A | no | 3 distinct: `CA`, `TX`, `WI` |
| `d` | int16 | day index | no | 1…1941 (training), 1942…1969 (holdout, separate file) |
| `y` | int16 | units sold | no | ≥ 0; 0 means no sale, not missing |

### `calendar.csv` → `data/interim/calendar.parquet`

| Column | dtype | Units | Nullable | Notes |
|---|---|---|---|---|
| `d` | int32 | day index | no | **Materialised here**: the CSV has no `d` column; row order *is* the day index (row 1 = `d_1` = 2011-01-29) |
| `date` | date | N/A | no | |
| `wm_yr_wk` | int32 | Walmart week | no | the join key to `sell_prices.csv` |
| `weekday`, `wday` | string, int8 | N/A | no | `wday` 1 = Saturday |
| `month`, `year` | int8, int16 | N/A | no | |
| `event_name_1/2`, `event_type_1/2` | string | N/A | **yes** (`"NA"`) | two concurrent events possible |
| `snap_CA`, `snap_TX`, `snap_WI` | int8 | 0/1 | no | SNAP benefit issuance; **schedules differ by state** |

### `sell_prices.csv` → `data/interim/prices_daily.parquet`

| Column | dtype | Units | Nullable | Notes |
|---|---|---|---|---|
| `unique_id` | string (dict) | N/A | no | |
| `d` | int16 | day index | no | weekly price fanned out to days via `wm_yr_wk` |
| `sell_price` | **float64** | USD | no | `DOUBLE`, not `FLOAT`: at float32 the recomputed `Dollar_Sales` drift from the official file by up to 1.7e-02 purely from rounding, which reads as a real disagreement |

**Absent rows are meaningful.** Not every `(series, day)` has a price: a product with no
price in a week was not on sale. Those rows are **missing, not zero**, and the inner join
in `hierarchy/weights.py` is what makes the dollar weights match the official file.

## Measured difficulty

Unpivoting `sales_train_evaluation.csv` to long format (DuckDB, this machine, 2026-07-25):

- **59,181,090 rows** (30,490 × 1,941); **66,927,173** total units sold
- **68.0% of all daily observations are exactly zero** → intermittent demand. This is the
  measured justification for the Croston family and for `objective="tweedie"`. **MSE is
  the wrong loss.**
- **55.3% zeros in the holdout window** (`d_1942…d_1969`)
- **13,435 of 30,490 series (44.1%) sold nothing in their first 365 days** → products
  launch mid-panel. **The RMSSE scale denominator must therefore be computed only from
  each series' first non-zero sale onward.** Getting this wrong is the single most common
  M5 implementation bug; `metrics/scaling.py` documents the direction of the error and
  `tests/metrics/test_scaling.py` proves the mask changes the answer by 10.89× on a
  synthetic 365-leading-zero series.
- Stage cost: **17.9 s wall, 1.70 GB peak RSS** (`COPY … TO` streaming, not materialised)

## Derived artifacts (all gitignored)

| Path | Rows | Contents |
|---|---|---|
| `data/interim/sales_long.parquet` | 59,181,090 | `unique_id, d, y`: training only, `d_1…d_1941` |
| `data/interim/holdout_long.parquet` | 853,720 | `d_1942…d_1969`. **A separate file on purpose:** a feature builder physically cannot read the holdout from `sales_long.parquet` |
| `data/interim/items.parquet` | 30,490 | the dimension table; strings live here, never in the 59 M-row fact table |
| `data/interim/calendar.parquet` | 1,969 | |
| `data/interim/prices_daily.parquet` | 47,735,397 | |
| `data/processed/weights.parquet` | 42,840 | the **verified** weight vector in canonical row order |
| `data/processed/summing_matrix.npz` | N/A | sparse `S`, 42,840 × 30,490, 365,880 nnz |
