# syntax=docker/dockerfile:1.7
# Multi-stage CPU-safe production Dockerfile for Track 04 L4 Graduation Capstone
# Features: pinned uv builder, PyTorch CPU index, non-root UID 10001, HTTP /readyz HEALTHCHECK, uvicorn factory

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml ./
COPY sdc_t04_p4_genai_service ./sdc_t04_p4_genai_service
COPY data ./data
COPY genai_service.py ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        --no-cache \
        .

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv
COPY --from=builder --chown=10001:10001 /app/sdc_t04_p4_genai_service ./sdc_t04_p4_genai_service
COPY --from=builder --chown=10001:10001 /app/data ./data
COPY --from=builder --chown=10001:10001 /app/genai_service.py ./genai_service.py

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["uvicorn", "sdc_t04_p4_genai_service.app:create_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
