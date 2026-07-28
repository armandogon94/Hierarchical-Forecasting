# Multi-stage, non-root, CPU-only. ADR 0007: Linux containers on macOS have no MPS,
# so the container can only ever produce a CPU number -- which is exactly the number
# this repo publishes.
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
# Lockfile first so a source edit does not invalidate the dependency layer.
COPY pyproject.toml uv.lock ./
# CPU-only torch: the default wheel would pull ~2 GB of CUDA into an image that can
# never use a GPU.
ENV UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN uv sync --locked --no-install-project


FROM python:3.12-slim AS runtime

# PY overrides the Makefile's `PY ?= uv run python`. The runtime stage deliberately
# carries the resolved .venv and NOT the uv binary, so `uv run` would fail here with
# "command not found"; /app/.venv/bin/python is the same interpreter uv would have
# picked, minus a resolver that has no lockfile work left to do.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PY=python \
    FORECAST_ACCELERATOR=cpu \
    OMP_NUM_THREADS=4

# make for the documented entrypoints; libgomp1 for LightGBM (the manylinux wheel
# needs the system OpenMP runtime -- the macOS libomp story is ADR 0008).
RUN apt-get update \
 && apt-get install --no-install-recommends -y make libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 forecast
WORKDIR /app

COPY --from=builder --chown=forecast:forecast /app/.venv /app/.venv
COPY --chown=forecast:forecast . /app

# runs/ is .dockerignored on purpose (per-execution output, never baked into an image),
# so the pipeline creates it at runtime. WORKDIR made /app itself root-owned and --chown
# only touches what COPY creates, so hand the directory to the runtime user before
# dropping privileges. Without this, `make all-synthetic` dies on mkdir('runs').
RUN chown forecast:forecast /app

USER forecast

# The health check is an ARTIFACT check, not a port check: this image has no server.
HEALTHCHECK --interval=60s --timeout=20s --start-period=10s --retries=3 \
  CMD python -c "import sys; from cfg.schema import load_workflow; \
load_workflow('cfg/workflow_synthetic.yaml'); sys.exit(0)"

CMD ["make", "all-synthetic"]
