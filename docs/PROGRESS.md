# PROGRESS — `28-hierarchical-forecasting`

**This file is the resume point.** If a session ends mid-run, the next one starts by reading
`git log --oneline -15`, re-reading [`AGENT-BRIEF.md`](AGENT-BRIEF.md), and continuing from the first
unticked slice.

**Status: specification complete, implementation not started. Nothing below is ticked.**

Effort estimate: ≈45–60 focused hours. **Slices 0–5 (~38 h) are the shippable core** and stand alone
as a complete project. Slices 6–8 are additive; slice 8 is explicitly cuttable.

Rules: one git branch per slice · commit after each slice · never fabricate a number to close a box ·
a null result honestly measured closes the box just as well as a positive one.

---

## Slice 0 — Skeleton, data acquisition, green CI (4 h)

- [ ] `uv init`; `pyproject.toml` (`requires-python = ">=3.12"`, pinned direct deps); `uv.lock` committed
- [ ] `.python-version`, `.dockerignore`, `.pre-commit-config.yaml`, `Makefile`
- [ ] ruff + mypy + pytest configured and green on an empty tree
- [ ] `scripts/download_data.py` — hard SHA-256 assert `cc704ba1…eed774`, 3 bounded retries, idempotent skip, `--dest`
- [ ] Corrupted-byte test: non-zero exit with a **named exception**, not a later-stage traceback (AC #1)
- [ ] `datasets/prepare.py` — DuckDB `UNPIVOT` → `data/interim/sales_long.parquet` (int16 `y`, real dates)
- [ ] `datasets/panel.py` — `unique_id = item_id||'_'||store_id` built **here and only here**
- [ ] Daily price table joined through `wm_yr_wk`
- [ ] `scripts/make_sample.py` + committed `data/sample/` ≤1 MB + `MANIFEST.json`
- [ ] `data/README.md` complete: provenance URL, SHA-256, licence + no-redistribution, column dictionary, the no-`id` gotcha, measured counts
- [ ] `.github/workflows/ci.yml` — lint/type/test matrix
- [ ] **DEMO:** `make setup && make data` prints rows = 59,181,090 · zero rate ≈ 0.680 · peak RSS
- [ ] **DONE:** fresh clone reaches green `make test` in < 3 min, no credentials; CI badge green

## Slice 1 — The hierarchy and a WRMSSE you can PROVE is correct (8 h)

> **This slice IS the project. No model starts until it is green.**

- [ ] `cfg/hierarchy_m5.yaml` — the 12 levels declared as **data**
- [ ] `cfg/schema.py` — Pydantic validation; a typo fails at load
- [ ] `hierarchy/spec.py` → 12 level definitions
- [ ] `hierarchy/summing_matrix.py` — scipy CSR 42,840 × 30,490, `nnz == 365_880`, never densifies (AC #4)
- [ ] `hierarchy/aggregate.py` — sparse matmul, **exact integer** reproduction of all 12,350 non-bottom series (AC #5)
- [ ] `hierarchy/weights.py` — dollar-sales weights from sales × `sell_price`, last 28 **training** days, per-level normalised
- [ ] `metrics/scaling.py` — RMSSE denominator, TRAIN-ONLY, from each series' **first non-zero sale**
- [ ] `metrics/wrmsse.py` — per-series RMSSE → per-level weighted → **unweighted mean over 12 levels**
- [ ] Test: cardinalities `[1,3,10,3,7,9,21,30,70,3049,9147,30490]` asserted **individually** (AC #2)
- [ ] Test: weights match `weights_evaluation.csv` on all 42,840 rows, `max|Δ| < 1e-6`; each level sums to `1.0 ± 1e-9` (AC #3)
- [ ] Test: closed-form 3-series toy hierarchy
- [ ] Test: 365-leading-zero series masked correctly **+ a second test proving the mask is load-bearing** (AC #6)
- [ ] §0 leakage tripwire wired into `06_evaluate.py`: score below ≈0.52 ⇒ loud `SUSPICIOUS` banner, refuse to write without `--i-have-audited-this`
- [ ] **DEMO:** `01_build_hierarchy.py` prints the 12-level table + `WEIGHT PARITY: PASS (max abs diff …)`
- [ ] **DONE:** weight-parity test green; all-zeros holdout WRMSSE committed to `reports/metrics.jsonl` (AC #7)

## Slice 2 — Rolling-origin backtest harness + first real model (5 h)

- [ ] `datasets/folds.py` — 4 folds at `d_1829/1857/1885/1913`, h=28, **index math only, no data**
- [ ] Final leaderboard-comparable holdout: train `d_1…d_1941`, test `d_1942…d_1969` vs `sales_test_evaluation.csv`
- [ ] `backtest/engine.py` — per fold: features → fit → predict → aggregate → reconcile → score → JSONL; **restartable per fold**
- [ ] `backtest/leakage.py` — sentinel injector, usable as test **and** live assertion
- [ ] `models/protocols.py` + `models/registry.py` (unknown name **raises** `KeyError` listing available models)
- [ ] `models/baselines.py` — `AllZeros`, `Naive`, `SeasonalNaive(7)`
- [ ] `utils/runs.py`, `utils/run_meta.py`, `utils/logging.py`, `utils/seeding.py`, `utils/resources.py` (20 GB ceiling)
- [ ] Test: sentinel spike after cutoff ⇒ every feature column **bit-identical**; `max(train) < min(test)` for all 5 splits (AC #8)
- [ ] Test: `backtest/test_engine_restart.py` — resume-from-fold-2 == straight-through
- [ ] **DEMO:** `make backtest` gives the first honest SeasonalNaive WRMSSE on the holdout **and** 4-fold mean ± std
- [ ] **DONE:** cold-start re-run reproduces `metrics.jsonl` bit-for-bit at seed 1337 (AC #18)

## Slice 3 — Intermittent-demand classical family (5 h)

- [ ] `CrostonClassic`, `CrostonSBA`, `CrostonOptimized` adapters
- [ ] `ADIDA`, `IMAPA`, `TSB` adapters
- [ ] `AutoETS` adapter
- [ ] Per-method wall time + peak RSS measured over all 30,490 bottom series
- [ ] Per-model wall-clock budget lives in `cfg/`, not code; over-budget ⇒ restrict to levels 1–9 **with a `Coverage` column**, never silently
- [ ] `models/test_protocol_conformance.py` green for every registered model
- [ ] **DEMO:** `make backtest MODELS=classical` extends the table to ~10 measured rows
- [ ] **DONE:** `reports/RESULTS.md` states in two sentences why the Croston family exists (68.0% zeros) and **whether it actually beat SeasonalNaive — including if it didn't**

## Slice 4 — Global LightGBM with a Tweedie objective (8 h)

- [ ] `features/lags.py` — lag 7/28, rolling mean/std 7/28/180, days-since-last-sale
- [ ] `features/calendar.py` — wday, month, SNAP per state, event name/type one-hots, days-to-event
- [ ] `features/prices.py` — level, momentum, weeks-since-change, rank-in-dept
- [ ] `features/build.py` — every function takes `cutoff_day` and **refuses to read past it**
- [ ] `models/gbm.py` — global LightGBM `objective="tweedie"`, friendly `OSError` handler for missing `libomp`
- [ ] `cfg/hp_lightgbm.json` — dict-of-lists grid incl. `tweedie_variance_power`; **zero hyperparameters in Python**
- [ ] Both **recursive** and **direct-per-horizon** variants implemented and reported
- [ ] Memory asserted via `utils/resources.py` (expect ≈4–6 GB, ceiling 20 GB)
- [ ] Leakage test **still green** with the full feature set
- [ ] **DEMO:** `make gbm` + `reports/figures/gbm_vs_baseline_by_level.png`
- [ ] **DONE:** direct-vs-recursive comparison reported **even if recursive wins**

## Slice 5 — Reconciliation across all 12 levels (8 h) — headline slice

- [ ] `reconciliation/protocols.py`
- [ ] `reconciliation/bottom_up.py` — **own ~30-line implementation, written first**, as the parity oracle
- [ ] `reconciliation/methods.py` — `BottomUp`, `TopDown(forecast_proportions)`, `MiddleOut`, `MinTrace{ols, wls_struct, wls_var}` with `sparse_s=True`
- [ ] `MinTrace(mint_shrink)` attempted on the full hierarchy behind the memory guard
- [ ] Measured failure point recorded; fallback to reduced hierarchy (levels 1/2/3/9 = 84 series) **and** per-store sub-hierarchies; **both published**
- [ ] `reconciliation/coherence.py` — `‖S·ỹ_b − ỹ_a‖∞ < 1e-6` asserted **at runtime**, every reconciler × model (AC #9)
- [ ] Test: own BottomUp agrees with the library to `1e-9` on the **full** 42,840-series hierarchy (AC #10)
- [ ] `docs/adr/0005` carries the **measured** memory figure (AC #21)
- [ ] **DEMO:** `make reconcile && make report` → reconciliation table + 12-row per-level decomposition
- [ ] **DONE:** `reports/RESULTS.md` states plainly whether reconciliation helped, hurt, or did nothing — **with the exact delta**. No holdout tuning.

## Slice 6 — Global neural model + honest MPS-vs-CPU benchmark (6 h)

- [ ] `models/deep.py` — global N-HiTS via `neuralforecast` over all 30,490 bottom series
- [ ] `float32` forced; `PYTORCH_ENABLE_MPS_FALLBACK=1` set locally; `accelerator` config-driven
- [ ] No `torch.nn.MultiheadAttention` anywhere (stalls on MPS in torch 2.13.0) — `scaled_dot_product_attention` instead
- [ ] `cfg/hp_nhits.json`
- [ ] `scripts/bench_device.py` — identical-seed MPS vs CPU wall time + peak RSS
- [ ] Both device numbers published, **whichever wins**
- [ ] `reports/figures/device_benchmark.png`
- [ ] `docs/adr/0007` — why the **published** number is the CPU one
- [ ] **DONE:** same seed + accelerator reproduces the score to 3 decimals across two runs

## Slice 7 — Reports, diagrams, ADRs, anti-fabrication gate (6 h)

- [ ] `reports/RESULTS.md` complete: headline table, per-level decomposition, reconciliation effect, compute table
- [ ] **Null Results** section naming at least one thing that did not work, with the measured delta (AC #23)
- [ ] Leaderboard context: exact cited winner value **+ URL**, labelled `WARNING: unverified` until confirmed, and never as one of our numbers
- [ ] All six `.mmd` diagrams authored: `pipeline`, `hierarchy`, `backtest_folds`, `wrmsse`, `reconciliation`, `model_registry`
- [ ] Diagrams inlined in `README.md` / `docs/architecture.md`, each with **one sentence of rationale**
- [ ] `scripts/export_diagrams.py` → `docs/diagrams/*.svg`
- [ ] `scripts/capture_screenshots.py` → the five committed figures, regenerable via `make figures`
- [ ] All nine ADRs written (Context / Decision / Consequences)
- [ ] `scripts/check_results_table.py` — regenerates every table from `reports/metrics.jsonl`, exits 1 on diff
- [ ] Renderer **refuses** rows where `dataset == "m5-sample"` (AC #16)
- [ ] `.github/workflows/docs-drift.yml` — README tree + all results tables, fails on any diff
- [ ] `scripts/verify_fresh_clone.sh` written, executable, committed, CI-wired (Appendix A4)
- [ ] **DEMO:** one commit that edits a digit by hand and makes CI fail, **left in the history** as evidence (AC #15)
- [ ] **DONE:** `make verify` green; every README number carries its producing commit SHA; no number typed by a human

## Slice 8 — OPTIONAL / CUTTABLE: foundation-model zero-shot + probabilistic scoring (6 h)

> **HARD CUT if inference over 30,490 series exceeds 2 h. Cutting this slice is a success.**

- [ ] `models/foundation.py` — Chronos zero-shot; HF repo id **resolved from the library README at build time**
- [ ] Measured p50/p95 per-series latency, total wall, weights size on disk, USD = `$0.00`
- [ ] `Coverage` labelled explicitly if a seeded 2,000-series level-12 subset was used instead of full coverage
- [ ] Optional `metrics/pinball.py` — weighted scaled pinball loss, 9 M5 quantiles
- [ ] **DONE (either/or):** the row exists with measured latency and cost, **OR** `docs/adr/0010` records the **measured** reason it was cut

---

## Final gate — Appendix A6

- [ ] Every slice above complete and committed
- [ ] A4 check 1 — `./scripts/verify_fresh_clone.sh` **passes**, output pasted
- [ ] A4 check 2 — every README link resolves (no 000/404 presented as live)
- [ ] A4 check 3 — no agent scaffolding tracked (`git ls-files | grep -iE 'CLAUDE\.md|\.claude/|…'` prints nothing)
- [ ] A4 check 4 — every README number re-derived by the documented command
- [ ] Figures and diagrams committed and embedded with descriptive alt text
- [ ] AC #11 — peak RSS of `make all` never exceeded 20 GB, recorded in `run_meta.json`
- [ ] AC #13 — CI green on `{ubuntu, macos-14, windows} × {3.12, 3.13}`
- [ ] AC #14 — `docker compose run forecast make all-sample` matches the host to 6 decimals
- [ ] AC #19 — `mypy --strict` green on `hierarchy/ metrics/ reconciliation/ models/protocols.py`; ruff clean with `F401` + `ERA001` on
- [ ] AC #22 — no tracked file > 1 MB; repo under 15 MB; no data, no `__pycache__`, no `.DS_Store`, no `.claude/`
- [ ] AC #24 — 25+ atomic conventional commits, one branch per slice, each merged with a PR naming its demo
- [ ] `docs/AGENT-BRIEF.md` deleted or gitignored before any eventual publish
- [ ] This file fully ticked

---

## Notes / blockers

*Append dated entries here. If the same failure hits three times, write down what you tried, move to
the next slice, and come back — do not silently drop a check.*

- `2026-07-25` — Repository scaffolded from `_specs/28-hierarchical-forecasting.json`. Files created:
  `README.md` (honest placeholder), `LICENSE` (MIT + dataset NOTE), `.gitignore`, `pyproject.toml`,
  `docs/AGENT-BRIEF.md`, `docs/PROGRESS.md`, `docs/ports.example.md`. **Nothing installed, no venv, no
  data downloaded, no benchmark run.** One initial commit, local only, no remote.
