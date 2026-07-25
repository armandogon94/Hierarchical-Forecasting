# Port convention — `28-hierarchical-forecasting`

**Placeholder values only.** This file documents the convention. Real local values, if they ever
differ, go in gitignored `ops/ports.local.md` — never published.

Authoritative scheme: [`../../PORT-ALLOCATION.md`](../../PORT-ALLOCATION.md). Do not invent ports and
do not use framework defaults. Several of these repos run **simultaneously** on one machine; a
collision means a container fails to bind and a whole debugging cycle is spent on a non-bug.

## Assignment for this repo (`NN = 28`)

| Service | Pattern | Port | Used by this repo? |
|---|---|---|---|
| Frontend / web UI | `3NN0` | `3280` | **Reserved** — not bound in the committed scope |
| Backend API | `8NN0` | `8280` | **Reserved** — not bound in the committed scope |
| PostgreSQL | `54NN` | `5428` | **Reserved** — not bound; this project's store is Parquet + JSONL |
| Redis | `63NN` | — | Not allocated to this repo |
| Extra service | `9NN0` | `9280` | **MLflow**, if experiment tracking is added |

### Why most of these are reserved rather than bound

This is a **Template A (ML Research / Modeling)** repo. It is a pipeline, not a service: there is no
web UI, no HTTP API, and no relational database in the committed scope. Persistence is
`data/*.parquet` plus `runs/run_N/metrics.jsonl` plus committed `reports/metrics.jsonl`.

`9280` is the only port likely to be bound, and only if MLflow tracking lands.

`3280` / `8280` / `5428` are nonetheless **reserved to this repo and must not be borrowed by another
project.** If a later slice adds a results dashboard or a forecast-serving endpoint, use `3280` /
`8280` — not a framework default.

## Never bind these

| Port | Why |
|---|---|
| `5000`, `7000` | macOS **AirPlay Receiver**. A container appears to start, then is unreachable. |
| `11434` | **Ollama** runs locally. |
| `5432`, `6379` | Default Postgres / Redis. Collides with any local install and with every repo that lazily used the default. |
| `3000`, `8000` | Framework defaults. Guaranteed collision across parallel repos. |
| `80`, `443` | Reserved for a local reverse proxy. |

## Rules

1. Every port is an **overridable env var with a default**, in `docker-compose.yml`, `.env.example`,
   and the README:

   ```bash
   MLFLOW_PORT=${MLFLOW_PORT:-9280}
   # if a dashboard or API is ever added:
   FRONTEND_PORT=${FRONTEND_PORT:-3280}
   API_PORT=${API_PORT:-8280}
   POSTGRES_PORT=${POSTGRES_PORT:-5428}
   ```

2. Before declaring any slice done, verify nothing else holds the port:

   ```bash
   lsof -nP -iTCP:9280 -sTCP:LISTEN
   # must show only this project (or nothing at all)
   ```

3. If a port not listed here is genuinely needed, take the next free one in this repo's block
   (`3281`, `8281`, `9281`, …) and **record it in `../../PORT-ALLOCATION.md`.**

4. Never publish real production topology. Placeholders here; anything real in gitignored
   `ops/ports.local.md`.
