#!/usr/bin/env bash
# Clone THIS repo into a throwaway directory and run the documented quickstart exactly
# as a stranger would. Cleans up after itself, always.
#
# The whole point: only COMMITTED files exist in the clone. Anything untracked that the
# quickstart needs is a BUG, and this is the only check that reliably finds it.
#
# Wired into .github/workflows/ci.yml as the `verify-fresh-clone` job, so the guarantee
# holds for every future commit rather than just once.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
cleanup() { cd /; rm -rf "$WORK"; }
trap cleanup EXIT INT TERM

echo "==> Cloning committed HEAD into $WORK"
git clone --quiet "$REPO_ROOT" "$WORK/clone"
cd "$WORK/clone"
echo "    HEAD $(git rev-parse --short=12 HEAD)"

# ── the documented quickstart, copied verbatim from README.md ─────────────────
echo "==> Running the documented quickstart"
uv sync --locked
uv run make all-synthetic
# ─────────────────────────────────────────────────────────────────────────────

echo "==> Asserting the pipeline actually produced its artifacts"
# No HTTP service in this repo, so the health check is an ARTIFACT check.
for f in \
  runs/latest/run_meta.json \
  runs/latest/metrics.jsonl \
  reports/figures/results_by_level.png \
  reports/reconciliation_synthetic.jsonl
do
  [ -s "$f" ] || { echo "FAIL: expected artifact missing or empty: $f"; exit 1; }
  echo "    ok  $f"
done

echo "==> Asserting the metric is calibrated, not just present"
uv run python - <<'PY'
import json, pathlib
rows = [
    json.loads(line)
    for line in pathlib.Path("runs/latest/metrics.jsonl").read_text().splitlines()
    if line.strip()
]
assert rows, "metrics.jsonl is empty"
assert all(r["dataset"] == "synthetic" for r in rows), "offline run must be labelled synthetic"
z = [r for r in rows if r["model"] == "AllZeros"]
assert z, "the AllZeros reference row is mandatory -- there is no leaderboard without a baseline"
assert all(0.0 < r["wrmsse"] < 1e3 for r in rows), "implausible WRMSSE value"
# AllZeros must be the WORST model. If it is not, the metric is inverted or broken.
by = {}
for r in rows:
    if r["level"] == 1 and r["reconciler"] == "none":
        by.setdefault(r["model"], []).append(r["wrmsse"])
worst = max(by, key=lambda m: sum(by[m]) / len(by[m]))
assert worst == "AllZeros", f"AllZeros should be the worst model, but {worst} is"
print(f"    ok  {len(rows)} rows, AllZeros reference present and correctly worst")
PY

echo "==> Asserting the synthetic weight-parity gate ran and passed"
uv run python 01_build_hierarchy.py -c cfg/workflow_synthetic.yaml | grep -q "WEIGHT PARITY: PASS" \
  || { echo "FAIL: the weight-parity gate did not report PASS"; exit 1; }
echo "    ok  WEIGHT PARITY: PASS"

echo "==> Asserting synthetic numbers cannot reach a results table (AC #16)"
mkdir "$WORK/fixture-reports"
cp reports/metrics_synthetic.jsonl "$WORK/fixture-reports/metrics.jsonl"
if uv run python scripts/check_results_table.py \
  --render --reports "$WORK/fixture-reports" >/dev/null 2>&1
then
  echo "FAIL: renderer accepted synthetic rows"; exit 1
fi
echo "    ok  renderer rejected synthetic rows"

echo "==> Asserting no local M5-derived sample is tracked"
if [ -n "$(git ls-files data/sample)" ]; then
  echo "FAIL: data/sample must be local-only and absent from the Git index"; exit 1
fi
echo "    ok  data/sample is absent from the Git index"

echo "==> Asserting no agent scaffolding is tracked"
if git ls-files | grep -iE 'CLAUDE\.md|AGENTS\.md|AGENT-BRIEF|PORT-MAP|^PLAN\.md|LOOP_|\.handoff|\.claude/'; then
  echo "FAIL: agent scaffolding is tracked in the repo"; exit 1
fi
echo "    ok  no agent scaffolding tracked"

echo "==> Running the test suite as documented"
uv run pytest -q

echo "PASS: fresh clone reproduces the documented quickstart."
