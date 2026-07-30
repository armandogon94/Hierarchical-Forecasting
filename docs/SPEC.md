# Temporal architecture bakeoff specification

Status: APPROVED for autonomous local implementation on 2026-07-30.

This is the authoritative specification for the temporal architecture bakeoff. It extends the
implemented repository described by `docs/PROGRESS.md`. It does not replace the historical
`docs/AGENT-BRIEF.md`.

## Objective

Measure whether deep temporal forecasters beat the existing LightGBM and statistical baselines on
the repository's full M5 task, and whether the existing reconciliation stage changes that ranking.

The result must be useful to an AI or ML engineering reviewer. A negative result is a valid result.
An unmeasured value is labelled `not measured` with its reason.

## Authorization boundary

- APPROVED: local code, tests, configuration, ignored run artifacts, local MLflow files, local
  Optuna SQLite storage, generated report artifacts, and long CPU training.
- APPROVED: use MPS when available, with an explicit CPU fallback.
- PROHIBITED: every Git command that writes, all network access, dataset downloads, cloud services,
  paid APIs, and changes outside this repository.
- PROHIBITED: changing the five evaluation windows, the WRMSSE implementation, the hierarchy, or
  the reconciliation algorithms.

## Reality audit

- IMPLEMENTED: full M5 Parquet panel, four rolling origins, the private-leaderboard holdout,
  origin-local weights, WRMSSE, sparse aggregation, LightGBM, statistical baselines,
  reconciliation, generated tables, and generated figures.
- IMPLEMENTED: a Python model registry and one shared `Forecaster` protocol.
- IMPLEMENTED: `mlflow==3.14.0`, `optuna==4.9.0`, `neuralforecast==3.2.0`,
  `mambapy==1.2.0`, and `torch==2.13.0` in the locked environment.
- MEASURED: `torch.backends.mps.is_available()` is false in the sandbox. Training in this run must
  record `cpu` and `cpu fallback: MPS unavailable in sandbox`.
- MEASURED: mambapy accepts a tensor shaped `(2, 16, 32)` and returns `(2, 16, 32)` for a
  two-layer model with model width 32.
- IMPLEMENTED: raw M5 data and all required derived local files are present.
- STALE: the prior project tracker says the neural stage is not implemented.
- STALE: `docs/bakeoff-status.html` previously said MLflow was missing.
- APPROVED ASSUMPTION: all deep entrants are target-history models. LightGBM retains its established
  calendar, price, and lag features. This is an end-to-end forecaster comparison, not a controlled
  feature-ablation study. The difference must be stated next to the result.

## Entrants

All entrants train from scratch. No external checkpoint or model weight is downloaded.

| Registry name | Family | Backend | Published library identity |
|---|---|---|---|
| `DLinear` | linear decomposition | NeuralForecast `DLinear` | `neuralforecast` 3.2.0 |
| `N-HiTS` | hierarchical interpolation MLP | NeuralForecast `NHITS` | `neuralforecast` 3.2.0 |
| `PatchTST` | patching transformer | NeuralForecast `PatchTST` | `neuralforecast` 3.2.0 |
| `MambaSSM` | selective state-space sequence model | custom NeuralForecast `BaseModel` adapter using `mambapy.mamba.Mamba` | `mambapy` 1.2.0, pure-PyTorch reimplementation, not the authors' `mamba_ssm` CUDA kernel |

The mambapy distinction is required in every published comparison because speed claims for the
authors' fused CUDA implementation do not transfer to this backend.

## Registry contract

Each entrant has one validated configuration entry containing:

- stable name and family;
- adapter and backend class;
- training-from-scratch checkpoint identity;
- library name and required version;
- final training hyperparameters;
- Optuna search space;
- parameter-count mode, which must be `runtime_exact`.

The factory resolves these entries. Adding a new neural architecture requires one entry and, only
when the backend class is novel, a small adapter. Training, tracking, scoring, and publication loops
must not be copied.

Exact parameter counts are computed from instantiated trainable tensors and exported by code. They
are never typed into a report.

## Data and evaluation invariants

- Dataset: `m5-full`.
- Bottom series: the existing canonical item by store order.
- Outer rolling cutoffs: `1829`, `1857`, `1885`, `1913`.
- Holdout cutoff: `1941`.
- Horizon: 28 days.
- Metric: the existing origin-local WRMSSE implementation.
- Hierarchy: the existing 12-level sparse summing matrix.
- Forecasts: produced at the bottom level, saved as float32, aggregated and scored from those exact
  saved bits.
- Negative forecasts: clipped to zero before scoring.
- Seeds: `1337`, `2027`, and `4099` for every stochastic final entrant.
- Device: resolve MPS only when available, otherwise CPU. Record the resolved device per run.
- Models train one at a time. After each fit, release the trainer and model, collect garbage, and
  clear the MPS cache when MPS exists.
- Peak RSS must remain below the existing 20 GB process ceiling and system memory free must remain
  above 25 percent before each heavy run.

## Model-selection protocol

The outer folds and holdout are evaluation data and are not used for model selection.

Optuna uses an inner validation window inside the first outer fold's training history:

- inner train: `d_1` through `d_1801`;
- inner validation: `d_1802` through `d_1829`;
- horizon: 28 days;
- weights: the existing origin-local weights for cutoff `d_1801`;
- objective: full-hierarchy WRMSSE;
- repeats: seeds `1337` and `2027` for every trial;
- uncertainty: sample standard deviation across the two seed measurements.

Each architecture gets a persistent Optuna study in `optuna.db`. The study count and search bounds
come from configuration. No holdout value is visible to the objective.

The search winner is separated from its runner-up only when:

`runner_up_mean - winner_mean > sqrt(winner_seed_std^2 + runner_up_seed_std^2)`

Otherwise the report must say the search did not separate the two configurations beyond seed noise.

Optuna's own parameter-importance calculation selects the parameter shown in each search figure.
No importance claim may be inferred by eye.

## Experiment tracking

MLflow uses the local file URI rooted at `mlruns/`. Optuna uses `sqlite:///optuna.db`.
Both paths are ignored by Git.

Every training invocation logs:

- complete resolved model and workflow parameters;
- model, family, fold, and stage;
- seed;
- objective and per-level metrics that are available at that stage;
- fit, predict, and total wall time;
- resolved device and fallback reason;
- exact parameter count when defined;
- peak RSS;
- Python and relevant library versions;
- Git SHA and dirty status.

Every Optuna trial has one MLflow parent run. Each seed repeat is a nested child run. Final outer
fold and holdout fits are separate MLflow runs.

## Generated publication artifacts

Raw MLflow and Optuna stores are local-only. The following small artifacts are generated and
publishable:

- `reports/deep_search_leaderboard.json`: every trial, both seed values, mean, standard deviation,
  rank, importance values, and the winning resolved parameters;
- `reports/architecture_bakeoff_measurements.jsonl`: every final architecture, seed, fold,
  hierarchy level, and base score;
- `reports/architecture_bakeoff_leaderboard.json` and its CSV companion: compact aggregates,
  uncertainty, parameter count, fit time, predict time, peak RSS, device, reconciliation state,
  and source row counts;
- `reports/figures/architecture_bakeoff_by_level.png`: per-level outer-fold means with fold
  spread;
- `reports/figures/architecture_search.png`: Optuna-derived importance and trial response;
- `reports/figures/architecture_reconciliation.png`: ranking before and after reconciliation;
- generated Markdown table regions in `README.md` and `reports/RESULTS.md`.

Every figure title states a measured finding. Every caption includes a
`What this does not support:` clause.

## Required readings from the result

The report answers these questions from generated artifacts:

1. Does any deep model beat LightGBM at any hierarchy level by more than fold spread?
2. Does any deep model beat LightGBM on headline WRMSSE by more than seed noise?
3. Does DLinear beat one or more higher-capacity entrants?
4. Does reconciliation change the architecture ranking?
5. Does the best configuration's lead over the search runner-up exceed combined seed noise?

When the evidence does not separate models, the wording is `the comparison does not separate
them`, followed by the measured gap and uncertainty.

## Acceptance criteria

1. The registry includes DLinear, N-HiTS, PatchTST, and MambaSSM.
2. Registry validation rejects a missing family, backend, version, parameter-count mode, final
   configuration, or search space.
3. Every entrant satisfies `Forecaster`, produces finite non-negative forecasts, and is
   deterministic for a fixed seed on the committed synthetic fixture.
4. The mambapy adapter returns the configured horizon without importing `mamba_ssm`.
5. The deep stage runs in a torch-only process and the existing LightGBM safety guard remains green.
6. MLflow and Optuna are local, resumable, and ignored by Git.
7. Every Optuna trial and seed repeat appears in MLflow.
8. Final runs cover all five unchanged evaluation windows and all three configured seeds.
9. All four entrants are scored at all 12 hierarchy levels.
10. Every published architecture row includes exact parameter count when the backend exposes
    trainable tensors, fit time, predict time, peak RSS, resolved device, fold spread, and seed
    spread.
11. Reconciliation is measured on the final entrants using existing methods, with no tuning on the
    holdout.
12. The search leaderboard and architecture leaderboard are regenerated by one documented command.
13. Search and result figures regenerate from machine-readable artifacts and fail a drift check.
14. README and `reports/RESULTS.md` tables are generated from artifacts and contain no hand-typed
    measurement.
15. A repository-wide text check finds no U+2014 character in any changed text file.
16. Focused RED failures are captured before implementation, then focused tests, the full suite,
    lint, strict types, report drift, and figure drift pass.
17. `docs/PROGRESS.md` records exact commands, results, limitations, every changed file, and one
    precise next action.

## Dependency-wave plan

### BAKE-1: Registry and tracking contracts

- Status: complete.
- Dependencies: provisioned locked environment.
- Consumers: adapters, search, final training, reports.
- Wave and lane: wave 1, contract.
- File ownership: config schemas, registry, tracking utility, focused tests, Git ignore rules.
- User-visible acceptance: four validated entries and a local tracking configuration.
- Safety invariants: no network, no Git writes, no untracked raw store in publication.
- RED command: `UV_CACHE_DIR=/private/tmp/hf-uv-cache uv run pytest -q tests/models/test_deep_registry.py tests/utils/test_tracking.py`.
- Expected RED: missing modules, schemas, and registry entries.
- GREEN command: the same command with all tests passing.
- Integration: config validation and protocol tests.
- QA evidence: generated registry export.
- Side effects: local source and ignored tracking directories only.
- Recovery: remove new registry entries and tracking utility.
- Parallel-safe-with: none, shared contract.

### BAKE-2: Shared deep adapters

- Status: complete.
- Dependencies: BAKE-1.
- Consumers: search and final bakeoff.
- Wave and lane: wave 2, implementation.
- File ownership: `models/deep.py`, deep entrypoint, adapter tests.
- User-visible acceptance: all four entrants fit and forecast the synthetic fixture.
- Safety invariants: one training loop, finite non-negative outputs, CPU fallback recorded.
- RED command: focused adapter and protocol tests before the implementation.
- GREEN command: focused adapter tests plus registry protocol conformance.
- Integration: one synthetic end-to-end deep run.
- QA evidence: saved forecast shapes and local MLflow rows.
- Side effects: ignored runs and tracking files.
- Recovery: remove adapters and generated ignored runs.
- Parallel-safe-with: none, shared trainer.

### BAKE-3: Resumable search and final bakeoff

- Status: complete.
- Dependencies: BAKE-2.
- Consumers: leaderboards and figures.
- Wave and lane: wave 3, experiments.
- File ownership: search runner, Optuna database, MLflow store, ignored run directories.
- User-visible acceptance: resumable studies and all final model by seed by fold measurements.
- Safety invariants: inner validation only for tuning, one heavy process at a time, memory checks
  before each run, checkpoint after each trial and fold.
- RED command: focused search-planning tests against a temporary SQLite study.
- GREEN command: focused tests and a synthetic one-trial study.
- Integration: full M5 search, then final full M5 runs.
- QA evidence: Optuna trial records, MLflow runs, saved forecasts, measured memory.
- Side effects: ignored local experiment stores.
- Recovery: resume from persisted studies and completed run markers.
- Parallel-safe-with: none, one heavy process at a time.

### BAKE-4: Reconciliation and publication

- Status: complete.
- Dependencies: BAKE-3.
- Consumers: hiring reviewer and fresh-clone verifier.
- Wave and lane: wave 4, reporting and verification.
- File ownership: reconciliation seed keys, export scripts, generated JSON, figures, README,
  results report, architecture docs, tracker.
- User-visible acceptance: both research questions answered with uncertainty and limitations.
- Safety invariants: generated values only, every missing value explicit, no unsupported speed
  claim for mambapy.
- RED command: focused renderer and figure-contract tests.
- GREEN command: focused reporting tests.
- Integration: full verification gate and fresh-clone verifier.
- QA evidence: rendered figures inspected at original resolution and final HTML handoff.
- Side effects: generated publishable artifacts only.
- Recovery: regenerate from the prior committed metric artifacts.
- Parallel-safe-with: none, final integration.
