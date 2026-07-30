# Hierarchical Demand Forecasting -- one command per pipeline stage.
#
# Stage budget: no target may exceed 25 minutes of wall time. `make all` lands well
# under 2 hours on an M-series MacBook Pro. Every heavy target runs ALONE -- there is
# no parallel recipe here on purpose.

SHELL     := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

CFG        ?= cfg/workflow_m5_full.yaml
CFG_SAMPLE ?= cfg/workflow_m5_sample.yaml
CFG_SYNTHETIC ?= cfg/workflow_synthetic.yaml
HP_GBM     ?= cfg/hp_lightgbm.json
HP_DEEP    ?= cfg/deep_best.json
PY         ?= uv run python
MMDC       ?= npx --yes @mermaid-js/mermaid-cli@11.16.0

# ADR 0007: the PUBLISHED number is always CPU. Override only for the local
# MPS-vs-CPU benchmark, never for a results-table row.
export FORECAST_ACCELERATOR ?= cpu
# Without this an unimplemented MPS op raises NotImplementedError mid-epoch.
export PYTORCH_ENABLE_MPS_FALLBACK ?= 1

.PHONY: help setup data sample synthetic hierarchy backtest classical gbm deep-search \
        architecture-bakeoff architecture-report reconcile report figures figures-check \
        diagrams diagrams-check test test-fast lint format types verify all \
        all-sample all-synthetic \
        clean-raw clean-runs

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ── environment + data ───────────────────────────────────────────────────────

setup:  ## Create .venv from uv.lock (exact, reproducible resolution)
	uv sync --locked
	@echo "NOTE (macOS only): lightgbm needs Homebrew's libomp -> brew install libomp"

data:  ## Download m5.zip (sha256-verified) and build the Parquet panel
	$(PY) scripts/download_data.py
	$(PY) 00_prepare_data.py -c $(CFG)

sample:  ## Regenerate the local-only M5-derived fixture from data/raw/
	$(PY) scripts/make_sample.py -c $(CFG)

synthetic:  ## Regenerate the committed, freely redistributable offline fixture
	$(PY) scripts/make_synthetic_retail.py

# ── pipeline ─────────────────────────────────────────────────────────────────

hierarchy:  ## Build S, recompute the weights, run the WEIGHT PARITY gate
	$(PY) 01_build_hierarchy.py -c $(CFG) --verify-aggregation

backtest:  ## Rolling-origin backtest of the baseline family
	$(PY) 02_backtest_baselines.py -c $(CFG)

classical:  ## Croston family / ADIDA / IMAPA / TSB
	$(PY) 02_backtest_baselines.py -c $(CFG) \
	  -m CrostonClassic,CrostonSBA,CrostonOptimized,ADIDA,IMAPA,TSB \
	  -p cfg/hp_classical.json

gbm:  ## Global LightGBM, Tweedie objective, direct + recursive
	$(PY) 03_train_gbm.py -c $(CFG) -p $(HP_GBM)

deep-search:  ## Resume the local Optuna search, with every seed logged to MLflow
	$(PY) scripts/run_deep_search.py -c $(CFG)

architecture-bakeoff:  ## Run controls plus four deep entrants across all final seeds and folds
	$(PY) scripts/run_architecture_bakeoff.py -c $(CFG)

architecture-report:  ## Export the tracked architecture leaderboard, figures, and prose
	$(PY) scripts/archive_architecture_measurements.py
	$(PY) scripts/export_architecture_bakeoff.py

reconcile:  ## Apply every reconciler to the saved base forecasts
	$(PY) 05_reconcile.py -c $(CFG)

report:  ## Regenerate every table in README.md and reports/RESULTS.md
	$(PY) scripts/publish_metrics.py -c $(CFG)
	$(PY) scripts/check_results_table.py --render
	$(MAKE) architecture-report

figures:  ## Regenerate every committed figure from reports/metrics.jsonl
	$(PY) scripts/capture_screenshots.py

figures-check:  ## Fail when a committed figure is missing or differs from a fresh render
	$(PY) scripts/capture_screenshots.py --check

diagrams:  ## Render every committed Mermaid SVG
	@for source in docs/diagrams/*.mmd; do \
	  svg="$${source%.mmd}.svg"; \
	  $(MMDC) -i "$$source" -o "$$svg"; \
	done

diagrams-check:  ## Fail when rendered Mermaid text crosses its containing shape
	MMDC_BIN="$(MMDC)" $(PY) scripts/check_diagram_text.py

# ── quality gates ────────────────────────────────────────────────────────────

test:  ## Full test suite
	uv run pytest -q

test-fast:  ## Skip the tests that need the full M5 panel
	uv run pytest -q -m "not slow and not full_data"

lint:  ## ruff check + format check
	uv run ruff check .
	uv run ruff format --check .

format:  ## Apply ruff formatting
	uv run ruff check --fix .
	uv run ruff format .

types:  ## mypy --strict on the correctness core
	uv run mypy --strict hierarchy metrics reconciliation models/protocols.py

verify:  ## lint + types + tests + the anti-fabrication gate
	$(MAKE) lint
	$(MAKE) types
	$(MAKE) test
	$(PY) scripts/check_results_table.py --check
	$(PY) scripts/export_architecture_bakeoff.py --check
	$(MAKE) figures-check

# ── composites ───────────────────────────────────────────────────────────────

all:  ## Full pipeline on the real panel, one heavy stage at a time
	$(MAKE) data
	$(MAKE) hierarchy
	$(MAKE) backtest
	$(MAKE) classical
	$(MAKE) gbm
	$(MAKE) reconcile
	$(MAKE) report
	$(MAKE) figures
	$(MAKE) diagrams

all-sample:  ## Full pipeline on the local-only M5 fixture (run make data && make sample first).
	$(PY) 01_build_hierarchy.py -c $(CFG_SAMPLE)
	$(PY) 02_backtest_baselines.py -c $(CFG_SAMPLE)
	$(PY) 05_reconcile.py -c $(CFG_SAMPLE)
	$(PY) scripts/capture_screenshots.py --config $(CFG_SAMPLE)

all-synthetic: synthetic  ## Offline end-to-end pipeline on the committed synthetic fixture.
	$(PY) 01_build_hierarchy.py -c $(CFG_SYNTHETIC)
	$(PY) 02_backtest_baselines.py -c $(CFG_SYNTHETIC)
	$(PY) 05_reconcile.py -c $(CFG_SYNTHETIC)
	$(PY) scripts/capture_screenshots.py --config $(CFG_SYNTHETIC)

# ── housekeeping ─────────────────────────────────────────────────────────────

clean-raw:  ## Delete the 466 MB of extracted CSVs. The Parquet is the real input.
	rm -f data/raw/m5/*.csv
	@echo "OK: 466 MB reclaimed. data/interim/*.parquet is the input from here on."

clean-runs:  ## Delete every run directory (reports/ is regenerable from runs/)
	rm -rf runs/run_* runs/latest
