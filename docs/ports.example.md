# Ports: `Hierarchical-Forecasting`

This repo runs **simultaneously** with other projects on one machine. Binding a
framework default causes a collision that wastes a whole debugging cycle on a non-bug.

| Service | Port | Env var | Bound today? |
|---|---|---|---|
| Frontend / web UI | `3280` | `FORECAST_UI_PORT` | **no**: reserved |
| Backend API | `8280` | `FORECAST_API_PORT` | **no**: reserved |
| PostgreSQL | `5428` | `FORECAST_PG_PORT` | **no**: reserved |
| Redis | N/A | N/A | not used |
| MLflow (extra) | `9280` | `MLFLOW_PORT` | **no**: see below |

## What this repo actually binds: nothing

This is a modelling repository. It has **no web UI, no API and no database** in the
committed scope, so **no port is bound at all**. Experiment tracking is a poor-man's
MLflow: auto-incrementing `runs/run_N/` directories with `run_meta.json`, which needs
no server.

The four ports above are **reserved to this repository** and must not be borrowed by
another project on the same machine. If a later stage adds a results dashboard or a
serving endpoint, it uses `3280` / `8280`, never a framework default.

## Rules

- **Never** bind `5432`, `6379`, `3000`, `8000`, `5000`, `7000`, `11434`.
  `5000`/`7000` are taken by macOS AirPlay Receiver; `11434` by Ollama.
- Express every port as an overridable env var, e.g. `MLFLOW_PORT=${MLFLOW_PORT:-9280}`.

## Verify nothing is bound

```bash
for p in 3280 8280 5428 9280; do
  printf 'port %s: ' "$p"
  lsof -nP -iTCP:"$p" -sTCP:LISTEN 2>/dev/null | tail -n +2 || echo "free"
done
```
