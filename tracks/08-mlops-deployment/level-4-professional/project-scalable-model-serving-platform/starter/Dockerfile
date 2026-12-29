# syntax=docker/dockerfile:1.7
# Multi-stage production Dockerfile for Track 08 L4 Graduation Capstone (uv + non-root UID 10001 + HTTP /readyz HEALTHCHECK)
# Run `uv lock` inside starter/ before building: docker build -t sdc-l4-platform:1.0.0 .

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY platform_pkg ./platform_pkg
COPY serving_platform.py ./

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PATH="/app/.venv/bin:$PATH" \
    PLATFORM_WORK_DIR="/tmp/platform_state"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --from=builder --chown=10001:10001 /app/platform_pkg ./platform_pkg
COPY --from=builder --chown=10001:10001 /app/serving_platform.py ./serving_platform.py

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["uvicorn", "platform_pkg.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
