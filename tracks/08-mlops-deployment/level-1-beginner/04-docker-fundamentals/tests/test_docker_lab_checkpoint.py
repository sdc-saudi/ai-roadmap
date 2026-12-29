"""Deterministic Proof-of-Build checkpoint tests for Track 08 / Station 04."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx


def test_bundled_dockerfile_passes_all_security_and_uv_checks(
    sdc_t08_s04_linter: Any, sdc_t08_s04_examples_dir: Path
) -> None:
    df_text = (sdc_t08_s04_examples_dir / "Dockerfile").read_text(encoding="utf-8")
    report = sdc_t08_s04_linter.lint_dockerfile(df_text, has_clean_dockerignore=True)
    assert report.ok is True
    assert report.issues == []
    assert report.uses_uv_builder is True
    assert report.uses_buildkit_cache is True
    assert report.uses_frozen_no_dev is True
    assert report.uses_glibc_slim_runtime is True
    assert report.non_root_user == "10001:10001"
    assert report.exec_form_cmd is True
    assert report.has_real_http_healthcheck is True
    assert report.estimated_size_mb <= 200


def test_bundled_dockerignore_passes_hygiene_audit(
    sdc_t08_s04_linter: Any, sdc_t08_s04_examples_dir: Path
) -> None:
    ignore_text = (sdc_t08_s04_examples_dir / ".dockerignore").read_text(encoding="utf-8")
    report = sdc_t08_s04_linter.lint_dockerignore(ignore_text)
    assert report.ok is True
    assert report.missing_entries == []


def test_linter_rejects_latest_tag_and_single_stage_dockerfile(sdc_t08_s04_linter: Any) -> None:
    naive = """
FROM python:latest
WORKDIR /app
COPY . .
RUN pip install fastapi
CMD ["uvicorn", "app:app"]
"""
    report = sdc_t08_s04_linter.lint_dockerfile(naive, has_clean_dockerignore=False)
    assert report.ok is False
    assert any(":latest" in i for i in report.issues)
    assert any("multi-stage" in i for i in report.issues)
    assert report.estimated_size_mb > 1200


def test_linter_flags_alpine_musl_wheel_pitfall(sdc_t08_s04_linter: Any) -> None:
    alpine_df = """
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
FROM python:3.12-alpine AS runtime
COPY --from=builder /app/.venv /app/.venv
COPY app.py ./app.py
USER 10001:10001
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"]
CMD ["uvicorn", "app:app"]
"""
    report = sdc_t08_s04_linter.lint_dockerfile(alpine_df)
    assert report.ok is False
    assert report.uses_glibc_slim_runtime is False
    assert any("-alpine" in i or "musl" in i for i in report.issues)


def test_linter_rejects_fake_print_ok_healthcheck(sdc_t08_s04_linter: Any) -> None:
    fake_probe_line = " ".join(["HEALTHCHECK", "CMD", "python", "-c", "\"print('ok')\""])
    fake_hc_df = "\n".join(
        [
            "FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder",
            "WORKDIR /app",
            "COPY pyproject.toml uv.lock ./",
            "RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev",
            "FROM python:3.12-slim-bookworm AS runtime",
            "COPY --from=builder /app/.venv /app/.venv",
            "COPY app.py ./app.py",
            "USER 10001:10001",
            fake_probe_line,
            'CMD ["uvicorn", "app:app"]',
        ]
    )
    report = sdc_t08_s04_linter.lint_dockerfile(fake_hc_df)
    assert report.ok is False
    assert report.has_real_http_healthcheck is False
    assert any("Fake HEALTHCHECK" in i for i in report.issues)


def test_linter_rejects_shell_form_cmd_that_blocks_sigterm(sdc_t08_s04_linter: Any) -> None:
    shell_cmd_df = """
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
FROM python:3.12-slim-bookworm AS runtime
COPY --from=builder /app/.venv /app/.venv
COPY app.py ./app.py
USER 10001:10001
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"]
CMD uvicorn app:app --host 0.0.0.0 --port 8000
"""
    report = sdc_t08_s04_linter.lint_dockerfile(shell_cmd_df)
    assert report.ok is False
    assert report.exec_form_cmd is False
    assert any("exec form" in i for i in report.issues)


def test_linter_rejects_root_user_and_hardcoded_secrets(sdc_t08_s04_linter: Any) -> None:
    leaky_df = """
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
FROM python:3.12-slim-bookworm AS runtime
ENV API_KEY=sk-hardcoded-leak-999
COPY --from=builder /app/.venv /app/.venv
COPY app.py ./app.py
USER root
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"]
CMD ["uvicorn", "app:app"]
"""
    report = sdc_t08_s04_linter.lint_dockerfile(leaky_df)
    assert report.ok is False
    assert any("root" in i for i in report.issues)
    assert any("Hardcoded secret" in i for i in report.issues)


def test_linter_catches_missing_buildkit_cache_and_broken_layer_order(sdc_t08_s04_linter: Any) -> None:
    bad_cache_df = """
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
WORKDIR /app
COPY app.py ./app.py
COPY pyproject.toml uv.lock ./
RUN uv sync
FROM python:3.12-slim-bookworm AS runtime
COPY --from=builder /app/.venv /app/.venv
USER 10001:10001
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz')"]
CMD ["uvicorn", "app:app"]
"""
    report = sdc_t08_s04_linter.lint_dockerfile(bad_cache_df)
    assert report.ok is False
    assert report.uses_frozen_no_dev is False
    assert report.uses_buildkit_cache is False
    assert any("Order layers" in i for i in report.issues)


def test_dockerignore_linter_reports_missing_entries(sdc_t08_s04_linter: Any) -> None:
    report = sdc_t08_s04_linter.lint_dockerignore("__pycache__\n")
    assert report.ok is False
    assert {".git", ".venv", ".env", "*.py[cod]"}.issubset(set(report.missing_entries))


def test_logical_instruction_parser_joins_multiline_continuations(sdc_t08_s04_linter: Any) -> None:
    snippet = """
# comment
RUN groupadd --gid 10001 appgroup \\
    && useradd --uid 10001 appuser
"""
    parsed = sdc_t08_s04_linter.parse_logical_instructions(snippet)
    assert len(parsed) == 1
    assert "groupadd --gid 10001 appgroup && useradd --uid 10001 appuser" in parsed[0]


async def test_companion_app_healthz_readyz_and_predict_succeed(sdc_t08_s04_app_mod: Any) -> None:
    application = sdc_t08_s04_app_mod.create_app(ready=True)
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://container-test") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            p = await client.post("/v1/predict", json={"features": [2.0, 1.5, 1.8, -1.0]})
            assert h.status_code == 200
            assert r.status_code == 200
            assert r.json()["status"] == "ready"
            assert p.status_code == 200
            body = p.json()
            assert body["label"] == 1
            assert 0.5 <= body["risk_probability"] <= 1.0


async def test_companion_app_returns_503_when_not_ready(sdc_t08_s04_app_mod: Any) -> None:
    application = sdc_t08_s04_app_mod.create_app(ready=False)
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://container-test") as client:
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.get("/readyz")).status_code == 503
            assert (await client.post("/v1/predict", json={"features": [0.1, 0.2, 0.3, 0.4]})).status_code == 503


async def test_companion_app_rejects_invalid_payload_with_422(sdc_t08_s04_app_mod: Any) -> None:
    application = sdc_t08_s04_app_mod.create_app(ready=True)
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://container-test") as client:
            r_extra = await client.post("/v1/predict", json={"features": [1.0, 1.0, 1.0, 1.0], "extra": 1})
            r_short = await client.post("/v1/predict", json={"features": [1.0, 2.0]})
            assert r_extra.status_code == 422
            assert r_short.status_code == 422


def test_station04_main_entrypoint_succeeds(sdc_t08_s04_linter: Any) -> None:
    assert sdc_t08_s04_linter.main() == 0
