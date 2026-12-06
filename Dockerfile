# syntax=docker/dockerfile:1
# =============================================================================
# PropVal Analytics — lean FastAPI inference image
#
#   docker build -t propval-api:2.0.0 .
#   docker run --rm -p 8000:8000 propval-api:2.0.0
#
# (Airflow's image is Dockerfile.astro; this root Dockerfile is the API only.)
# Two stages: dependencies are compiled/installed into a venv in `builder`,
# and only that venv + app code + champion artifacts reach the runtime image.
# =============================================================================

# ---------- Stage 1: build the virtualenv ------------------------------------
FROM python:3.12.16-slim-trixie AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Requirements first so this layer is cached until dependencies change.
COPY requirements.txt requirements-api.txt ./
# Bytecode is kept (precompiled .pyc = faster container cold starts); only the
# test suites bundled inside numpy/pandas/scipy/sklearn wheels are stripped.
RUN pip install -r requirements-api.txt \
    && find /opt/venv -depth -type d -name tests -path "*site-packages*" -exec rm -rf {} +

# ---------- Stage 2: runtime --------------------------------------------------
FROM python:3.12.16-slim-trixie AS runtime

LABEL org.opencontainers.image.title="propval-api" \
      org.opencontainers.image.description="PropVal Analytics housing valuation API (FastAPI)"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    INFERENCE_MODE=local \
    MODEL_PATH=artifacts/champion/model.joblib \
    METADATA_PATH=artifacts/champion/metrics.json \
    BATCH_STATS_PATH=artifacts/batch_stats.json \
    PREDICTION_LOG_PATH=artifacts/prediction_log.jsonl

# Unprivileged service account with a fixed UID (handy for volume ownership).
RUN groupadd --system --gid 10001 propval \
    && useradd --system --uid 10001 --gid propval --no-create-home --shell /usr/sbin/nologin propval

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=propval:propval app/ ./app/
# Champion bundled into the image (must exist at build time — see README).
COPY --chown=propval:propval artifacts/champion/ ./artifacts/champion/

USER propval
EXPOSE 8000

# Liveness probe without curl (keeps the image slim): stdlib urllib only.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('API_PORT','8000')}/health\", timeout=4)"]

# app.main's __main__ starts uvicorn on $API_HOST:$API_PORT.
CMD ["python", "-m", "app.main"]
