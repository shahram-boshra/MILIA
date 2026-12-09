# syntax=docker/dockerfile:1.7
# =============================================================================
# MILIA — uv-based multi-stage build (replaces the conda/mamba image).
# ONE Dockerfile, parameterized by accelerator. Build the variant you need:
#   docker build -t milia:cpu   .                        # default (ARG ACCEL=cpu)
#   docker build --build-arg ACCEL=cu130 -t milia:cu130 .
# A single image contains exactly ONE torch build (cpu | cu126 | cu130):
# CPU+GPU cannot coexist in one environment. "All accelerators" = a CI build
# matrix over ACCEL publishing one GHCR tag per variant (see docker-publish.yml).
# TPU is NOT a target: PyG's compiled kernels have no XLA backend and MILIA has no
# torch_xla code, so a TPU image would be non-functional for the GNN path.
# CUDA runtime libs ship INSIDE the torch/PyG wheels, so a slim base suffices; GPU
# use at runtime needs the host NVIDIA driver + `--gpus all` (nvidia-container-toolkit).
# Every image also carries the `hpo-postgres` extra (psycopg 3), so it can run as a worker of an HPO
# study shared through PostgreSQL (P2-4b; like optuna-dashboard's image, which bundles its RDB drivers).
# It also carries the `serve` extra (FastAPI + Uvicorn), so a deployment package is served by this image
# itself: generated serving Dockerfiles are `FROM` the published tag plus the package (F57-2).
# Refs: Astral uv — Docker guide; PyPA; PyTorch/PyG wheels bundle the CUDA runtime.
# =============================================================================

# Global build args (available to FROM lines; re-declared inside stages for RUN use).
ARG UV_VERSION=0.13.7          # pin uv for reproducible builds (the version used to validate the lock)
ARG ACCEL=cpu                  # cpu | cu126 | cu130

# Python base image — pinned by DIGEST (PA-0b / F33): a tag is mutable and can point to a different
# image on rebuild (Docker build best practices: "Pin base image versions"). This is the
# python:3.14-slim digest resolved on 2026-12-09 (3.14 is the newest version within requires-python;
# the full suite and a training run with DataLoader workers passed on it, F67). Written literally (not via an ARG) so
# Dependabot's `docker` ecosystem can refresh the digest by PR (.github/dependabot.yml, which ignores
# Python minor/major bumps: a new Python needs matching torch/PyG wheels). Both stages below use it.

# uv binary — aliased via FROM so the version ARG expands. Using ${ARG} directly in a
# `COPY --from=<image>:${ARG}` reference is an unresolved BuildKit limitation
# (moby/buildkit#1167, docker/cli#3356): it yields `uv:` → "invalid reference format".
# A FROM instruction CAN expand a global ARG, so we alias here and COPY by stage name.
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- Stage 0: base — pinned Python + uv + uv settings (no lock, no source) ----
# Common parent of the `deps` (→ builder → runtime) and `test-base` (→ test) chains. Nothing here
# depends on pyproject.toml/uv.lock, so everything derived from it before a `COPY ... uv.lock` stays
# cached across lock changes (Docker: a changed layer invalidates all later layers) — PA-0h / F36.
FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS base
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# ---- Stage 1: deps — third-party runtime dependencies from the committed lock (no project source) ----
# Base of `builder` (→ runtime). Cached until pyproject.toml/uv.lock change, so source edits never
# re-run dependency installation.
FROM base AS deps
ARG ACCEL

# Dependencies only (no project) — this layer is cached until pyproject.toml/uv.lock change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev --extra ${ACCEL} --extra hpo-postgres --extra serve

# ---- Stage 2: builder — project source + MILIA itself (feeds `runtime`) ----
FROM deps AS builder
ARG ACCEL
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra ${ACCEL} --extra hpo-postgres --extra serve

# Build-time verification (fails the build early): dist metadata + import, and the compiled PyG
# kernels run against this torch build (ABI/R1). Defined once in docker/verify_build.py and shared
# with the `test` stage. uv installs the project EDITABLE by default (PEP 660), so `milia_pipeline`
# legitimately resolves to the baked /app source — the single-copy state we want.
# --accel: the installed torch build must match this variant (cpu → no CUDA; cu130 → CUDA 13.0).
RUN /app/.venv/bin/python /app/docker/verify_build.py --accel "${ACCEL}"

# ---- Stage 3a: test-base — base + headless JRE (no lock): cached across uv.lock changes (PA-0h) ----
FROM base AS test-base
# Java (headless JRE) is needed to gate the opt-in `cdk_substructure` plugin's tests (Pace 11 /
# v1.14.0), which call the CDK engine via jpype. Use the distro DEFAULT headless JRE
# (`default-jre-headless`) rather than a pinned major version: the python:3.x-slim base tracks
# Debian stable (now Trixie → Java 21; openjdk-17 was dropped), so pinning a JRE version breaks on
# base bumps. CDK SubFPC values are integer SMARTS counts, independent of the JRE version.
# Without Java these tests importorskip (skip).
# F43 (PA-4): the test image mirrors the runtime's C/C++ toolchain (libgomp1 gcc g++ libc6-dev, PA-0b) so
# the suite can exercise torch.compile's Inductor backend exactly as the published image runs it.
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless \
    libgomp1 gcc g++ libc6-dev && \
    rm -rf /var/lib/apt/lists/*

# ---- Stage 3b: test-deps — full test environment (runtime + dev + cdk) from the lock ----
# Independent of `deps`: a `--target test` build never builds the runtime-deps chain, and a lock change
# re-runs only this sync (packages come from the BuildKit uv cache mount), not the JRE layer.
FROM test-base AS test-deps
ARG ACCEL
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --extra ${ACCEL} --extra dev --extra descriptors-cdk \
        --extra hpo-postgres --extra serve --extra onnx --extra mlflow

# ---- Stage 4: test — test-deps + project source, for in-image test runs (not published) ----
# Built with `--target test`; BuildKit builds only this chain (base → test-base → test-deps → test),
# never `deps`/`builder`/`runtime`. A source change re-runs only COPY + project install + verification;
# a lock change re-runs test-deps' sync, never the JRE.
FROM test-deps AS test
ARG ACCEL
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra ${ACCEL} --extra dev --extra descriptors-cdk --extra hpo-postgres \
        --extra serve --extra onnx --extra mlflow
RUN /app/.venv/bin/python /app/docker/verify_build.py --accel "${ACCEL}"
# GIT_PYTHON_REFRESH: the image has no git executable; MLflow (the mlflow extra) probes for a git
# commit through GitPython, which then prints a notice on every probe; "quiet" is GitPython's
# documented setting for that (MILIA records the training commit itself, deployment/registry.py).
ENV PATH="/app/.venv/bin:$PATH" \
    MILIA_LOG_DIR=/tmp \
    GIT_PYTHON_REFRESH=quiet
# e.g. docker run --rm <test-image> pytest -m smoke -q tests/

# ---- Stage 5: runtime — minimal, non-root, production (DEFAULT build target) ----
FROM python:3.14-slim@sha256:38252129834048ebaf378a26f982717f92dc6328708291e8638eb3d9c5940e58 AS runtime
# libgomp1: OpenMP runtime required by torch / scikit-learn at import.
# gcc g++ libc6-dev (PA-0b): torch.compile's default Inductor backend generates C++ kernels and compiles
# them at run time; without a working C++ compiler it raises InvalidCxxCompiler. Inductor also imports
# setuptools (torch.utils.cpp_extension), which torch itself declares. Both are verified at build time
# below (verify_build.py --compile).
# (If a runtime ImportError reports another missing .so — e.g. libXrender for some RDKit
#  drawing paths — add the minimal lib here; keep the set tight.)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 gcc g++ libc6-dev && \
    rm -rf /var/lib/apt/lists/*

# Non-root user — safe now that logging writes to $MILIA_LOG_DIR, not the package dir.
RUN useradd --create-home --uid 10001 milia

# Copy the fully-built app (source + /app/.venv) from the builder, owned by the app user.
COPY --from=builder --chown=milia:milia /app /app

# NVIDIA Container Toolkit: NVIDIA_VISIBLE_DEVICES "void"/unset → the NVIDIA runtime behaves like runc
# (no GPU exposed); "all" exposes every GPU when run with --runtime=nvidia. `--gpus` sets devices
# itself. Default "void" keeps the CPU image GPU-free; GPU variants pass --build-arg
# NVIDIA_VISIBLE_DEVICES=all (PA-0c). NVIDIA_DRIVER_CAPABILITIES is left unset: its documented default
# is "utility,compute", exactly what CUDA + nvidia-smi need.
ARG NVIDIA_VISIBLE_DEVICES=void
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MILIA_LOG_DIR=/tmp \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES}
WORKDIR /app
USER milia

# Re-declare so the build-arg value reaches this stage's provenance label and the check below.
ARG ACCEL

# Build-time proof on the image users actually run (non-root, with the toolchain): torch build matches
# the variant, and torch.compile builds + runs a CPU kernel. All scratch output (Inductor cache, logs)
# goes to one directory removed in the same layer; no .pyc is written, so the image content is unchanged.
RUN VERIFY_DIR="$(mktemp -d)" && \
    PYTHONDONTWRITEBYTECODE=1 HOME="${VERIFY_DIR}" MPLCONFIGDIR="${VERIFY_DIR}/mpl" \
    MILIA_LOG_DIR="${VERIFY_DIR}" TORCHINDUCTOR_CACHE_DIR="${VERIFY_DIR}/inductor" \
    /app/.venv/bin/python /app/docker/verify_build.py --accel "${ACCEL}" --compile && \
    rm -rf "${VERIFY_DIR}"
LABEL org.opencontainers.image.source="https://github.com/shahram-boshra/MILIA" \
      org.opencontainers.image.title="MILIA" \
      org.opencontainers.image.description="Molecular graph ML/DL pipeline (uv build, accelerator=${ACCEL})"

# `milia` is on PATH via /app/.venv/bin. Run: `docker run --rm milia:cpu --root-dir /data`
# Override for other entrypoints, e.g.: `docker run --rm --entrypoint python milia:cpu /app/main.py --help`
ENTRYPOINT ["milia"]
CMD ["--help"]
