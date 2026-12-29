# syntax=docker/dockerfile:1.7
# Multi-stage production Dockerfile for Level 2 Capstone ML CD Router (uv + non-root UID 10001)

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project

COPY ml_cd_pkg ./ml_cd_pkg
COPY train_and_register.py promotion_gate.py deploy_pipeline.py ./

# Train & export deterministic baseline ONNX artifact during build
RUN /app/.venv/bin/python train_and_register.py --store-dir /app/artifacts --git-sha build-v1

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PATH="/app/.venv/bin:$PATH" \
    ML_CD_STORE_DIR="/app/artifacts"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --from=builder --chown=10001:10001 /app/ml_cd_pkg ./ml_cd_pkg
COPY --from=builder --chown=10001:10001 /app/train_and_register.py ./train_and_register.py
COPY --from=builder --chown=10001:10001 /app/promotion_gate.py ./promotion_gate.py
COPY --from=builder --chown=10001:10001 /app/deploy_pipeline.py ./deploy_pipeline.py
COPY --from=builder --chown=10001:10001 /app/artifacts ./artifacts

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["uvicorn", "deploy_pipeline:create_production_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
