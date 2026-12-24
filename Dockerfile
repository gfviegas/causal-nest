# syntax=docker/dockerfile:1
#
# Works natively on amd64 and arm64 (Apple Silicon).
#
#   docker build --target runtime -t causal-nest .      # only the library, to run it or to build services on top
#   docker build -t causal-nest:dev .                   # plus tests, linters and notebooks
#
# To upgrade: R itself -> R_VERSION. R packages -> CRAN_SNAPSHOT. Python packages -> `uv lock --upgrade`.
ARG R_VERSION=4.5.3
ARG UV_VERSION=0.9.7

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------- R packages. Compilers stay in this stage.
FROM rocker/r-ver:${R_VERSION} AS r-packages

ARG CRAN_SNAPSHOT=2026-12-01
ENV CRAN_SNAPSHOT=${CRAN_SNAPSHOT}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake gfortran libcurl4-openssl-dev libglpk-dev libgmp-dev libgsl-dev libssl-dev libxml2-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY docker/install_r_packages.R /tmp/
RUN Rscript /tmp/install_r_packages.R

# ---------------------------------------------------------------- Runtime
FROM rocker/r-ver:${R_VERSION} AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends graphviz libglpk40 libgmp10 libgomp1 libgsl27 libxml2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=r-packages /usr/local/lib/R/site-library /usr/local/lib/R/site-library
COPY --from=uv /uv /usr/local/bin/uv

# The environment lives outside /app, so mounting the source code over /app does not hide it.
ENV UV_PYTHON=3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first: this layer is only rebuilt when the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project --no-default-groups

COPY causal_nest ./causal_nest
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-default-groups

# Fails the build if an R package can't be loaded from here, e.g. because of a missing system library.
RUN Rscript -e 'for (p in c("pcalg", "kpcalg", "RCIT", "bnlearn", "sparsebn", "CAM", "SID")) library(p, character.only = TRUE)'

CMD ["python"]

# ---------------------------------------------------------------- Development
FROM runtime AS dev

RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --all-groups

COPY . .
