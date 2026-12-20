"""Proof-of-Build checkpoint tests for Track 01 / Station 16 (CI/CD & Containers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_production_uv_dockerfile_passes_all_audits(sdc_t01_s16_gate_mod: Any) -> None:
    df_text = (EXAMPLES_DIR / "Dockerfile").read_text(encoding="utf-8")
    issues = sdc_t01_s16_gate_mod.audit_dockerfile(df_text)
    assert issues == []
    assert "ghcr.io/astral-sh/uv:python3.12-bookworm-slim" in df_text
    assert "uv sync --frozen --no-dev --no-install-project" in df_text
    assert "urllib.request.urlopen" in df_text


def test_dockerfile_auditor_catches_fake_healthcheck_root_latest_and_secrets(sdc_t01_s16_gate_mod: Any) -> None:
    bad_df = "\n".join(
        [
            "FROM python:latest",
            "ENV OPENAI_API_KEY=sk-proj-9988776655443322",
            "COPY . .",
            'HEALTHCHECK CMD python -c "print(\'ok\')"',
            'CMD ["python", "app.py"]',
        ]
    )
    issues = sdc_t01_s16_gate_mod.audit_dockerfile(bad_df)
    joined = " | ".join(issues)
    assert "multi-stage" in joined.lower()
    assert ":latest" in joined.lower()
    assert "non-root" in joined.lower()
    assert "fake healthcheck" in joined.lower()
    assert "hardcoded secret" in joined.lower()


def test_dockerignore_covers_all_required_exclusions(sdc_t01_s16_gate_mod: Any) -> None:
    di_text = (EXAMPLES_DIR / ".dockerignore").read_text(encoding="utf-8")
    assert sdc_t01_s16_gate_mod.audit_dockerignore(di_text) == []

    incomplete = ".git\n__pycache__\n"
    missing = sdc_t01_s16_gate_mod.audit_dockerignore(incomplete)
    assert len(missing) >= 6


def test_github_actions_workflow_valid_yaml_and_job_graph(sdc_t01_s16_gate_mod: Any) -> None:
    wf_text = (EXAMPLES_DIR / "ai-eval-ci.reference.yml").read_text(encoding="utf-8")
    parsed = yaml.safe_load(wf_text)
    assert isinstance(parsed, dict)
    assert "jobs" in parsed
    assert sdc_t01_s16_gate_mod.audit_github_actions_workflow(wf_text) == []


def test_github_actions_auditor_flags_missing_dependencies(sdc_t01_s16_gate_mod: Any) -> None:
    broken_wf = yaml.safe_dump(
        {
            "name": "Broken CI",
            "on": {"push": {"branches": ["main"]}},
            "jobs": {
                "lint-and-secrets": {"runs-on": "ubuntu-24.04", "steps": []},
                "eval-regression-gate": {"runs-on": "ubuntu-24.04", "steps": []},
            },
        }
    )
    issues = sdc_t01_s16_gate_mod.audit_github_actions_workflow(broken_wf)
    joined = " | ".join(issues)
    assert "pull_request" in joined
    assert "docker-build-smoke" in joined
    assert "needs" in joined


@pytest.mark.parametrize(
    "secret_sample",
    [
        "token = 'sk-1234567890abcdef'",
        "token = 'sk-proj-1234567890abcdef'",
        "token = 'sk-ant-api03-abcdef123456'",
        "github = 'ghp_1234567890abcdefghij'",
        "hf = 'hf_AbCdEfGhIjKlMnOpQrSt'",
    ],
)
def test_secret_scanner_catches_hyphenated_and_prefixed_tokens(
    sdc_t01_s16_gate_mod: Any, secret_sample: str
) -> None:
    hits = sdc_t01_s16_gate_mod.scan_secrets(secret_sample, source_label="probe.py")
    assert len(hits) == 1


def test_eval_regression_gate_passes_and_blocks_all_three_regressions(sdc_t01_s16_gate_mod: Any) -> None:
    fixture = json.loads((EXAMPLES_DIR / "fixtures" / "eval_gate_runs.json").read_text(encoding="utf-8"))
    policy = sdc_t01_s16_gate_mod.EvalGatePolicy(**fixture["policy"])
    baseline = sdc_t01_s16_gate_mod.EvalMetrics(**fixture["baseline"])

    ok_dec = sdc_t01_s16_gate_mod.evaluate_regression_gate(
        baseline, sdc_t01_s16_gate_mod.EvalMetrics(**fixture["candidates"]["passing_candidate"]), policy
    )
    acc_bad = sdc_t01_s16_gate_mod.evaluate_regression_gate(
        baseline, sdc_t01_s16_gate_mod.EvalMetrics(**fixture["candidates"]["accuracy_regressed"]), policy
    )
    cit_bad = sdc_t01_s16_gate_mod.evaluate_regression_gate(
        baseline, sdc_t01_s16_gate_mod.EvalMetrics(**fixture["candidates"]["citation_regressed"]), policy
    )
    lat_bad = sdc_t01_s16_gate_mod.evaluate_regression_gate(
        baseline, sdc_t01_s16_gate_mod.EvalMetrics(**fixture["candidates"]["latency_regressed"]), policy
    )

    assert ok_dec.passed is True and ok_dec.violations == []
    assert acc_bad.passed is False and any("accuracy" in v.lower() for v in acc_bad.violations)
    assert cit_bad.passed is False and any("citation" in v.lower() for v in cit_bad.violations)
    assert lat_bad.passed is False and any("p95 latency" in v.lower() for v in lat_bad.violations)


@pytest.mark.asyncio
async def test_container_fastapi_entrypoint_health_ready_and_infer(sdc_t01_s16_app_mod: Any) -> None:
    app = sdc_t01_s16_app_mod.create_service_app(ready=True, prompt_version="prompt-v2.4")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        r_health = await client.get("/health")
        r_ready = await client.get("/ready")
        r_infer = await client.post(
            "/v1/infer",
            json={"query": "Check CI deployment health", "tenant_id": "tenant-ci"},
        )

    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"
    assert r_ready.status_code == 200 and r_ready.json()["ready"] is True
    assert r_infer.status_code == 200
    assert r_infer.headers["x-prompt-version"] == "prompt-v2.4"
    body = r_infer.json()
    assert body["tenant_id"] == "tenant-ci"
    assert len(body["citations"]) >= 1


@pytest.mark.asyncio
async def test_container_readiness_returns_503_when_not_ready(sdc_t01_s16_app_mod: Any) -> None:
    app = sdc_t01_s16_app_mod.create_service_app(ready=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        r_health = await client.get("/health")
        r_ready = await client.get("/ready")
        r_infer = await client.post("/v1/infer", json={"query": "Should fail ready check"})

    assert r_health.status_code == 200
    assert r_ready.status_code == 503
    assert r_infer.status_code == 503


def test_full_release_gate_cli_passes_for_passing_and_fails_for_regressed(sdc_t01_s16_gate_mod: Any) -> None:
    assert sdc_t01_s16_gate_mod.main(["--candidate", "passing_candidate"]) == 0
    assert sdc_t01_s16_gate_mod.main(["--candidate", "accuracy_regressed"]) == 1
    assert sdc_t01_s16_gate_mod.main(["--check-hygiene-only"]) == 0
