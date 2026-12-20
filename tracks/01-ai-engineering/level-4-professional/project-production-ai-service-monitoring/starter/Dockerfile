# syntax=docker/dockerfile:1.7

# Stage 1: Deterministic dependency build with Astral uv
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy manifest & optional lockfile first to maximize layer caching
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy modular production AI service and calibrated non-markdown fixtures
COPY app.py ./
COPY prod_ai_pkg ./prod_ai_pkg
COPY fixtures ./fixtures

# Stage 2: Minimal hardened non-root runtime image
FROM python:3.12.9-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dedicated unprivileged system user and group (least privilege)
RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup --no-create-home appuser

# Copy pre-built virtualenv and runtime files with appuser ownership
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/app.py /app/app.py
COPY --from=builder --chown=appuser:appgroup /app/prod_ai_pkg /app/prod_ai_pkg
COPY --from=builder --chown=appuser:appgroup /app/fixtures /app/fixtures

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2); sys.exit(0 if resp.status == 200 else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
