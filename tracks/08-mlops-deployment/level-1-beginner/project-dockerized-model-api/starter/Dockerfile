# syntax=docker/dockerfile:1.7
# Buildable multi-stage production Dockerfile using uv + Debian Bookworm slim (glibc ML wheels)

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project

COPY model_api_pkg ./model_api_pkg
COPY train_export_onnx.py model_api.py ./

# Export deterministic ONNX model + SHA-256 manifest verified via sklearn/ORT parity gate
RUN /app/.venv/bin/python train_export_onnx.py --output-dir /app/artifacts

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_MANIFEST_PATH="/app/artifacts/manifest.json"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --from=builder --chown=10001:10001 /app/model_api_pkg ./model_api_pkg
COPY --from=builder --chown=10001:10001 /app/model_api.py ./model_api.py
COPY --from=builder --chown=10001:10001 /app/artifacts ./artifacts

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["uvicorn", "model_api:app", "--host", "0.0.0.0", "--port", "8000"]
