"""Proof-of-Build checkpoint tests for Track 08 / Station 08 (CI/CD for ML — Hands-on Lab)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import yaml


def test_reference_workflow_passes_pyyaml_structural_and_security_validation(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str
) -> None:
    res = sdc_t08_s08_mod.validate_github_actions_workflow(sdc_t08_s08_workflow_text)
    assert res.passed is True, res.detail
    parsed = yaml.safe_load(sdc_t08_s08_workflow_text)
    assert len(parsed["jobs"]) == 4
    assert parsed["jobs"]["oidc-publish-staging"]["permissions"]["id-token"] == "write"


def test_workflow_validator_rejects_fake_echo_smoke_check(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str
) -> None:
    broken = sdc_t08_s08_workflow_text.replace(
        "curl -fsS http://127.0.0.1:8000/readyz",
        'echo "Smoke check passed; ready for deployment"',
    )
    res = sdc_t08_s08_mod.validate_github_actions_workflow(broken)
    assert res.passed is False
    assert "fake echo smoke test" in res.detail


def test_workflow_validator_rejects_static_aws_secret_keys(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str
) -> None:
    leaky = sdc_t08_s08_workflow_text + "\n# AWS_SECRET_ACCESS_KEY: leaked\n"
    res = sdc_t08_s08_mod.validate_github_actions_workflow(leaky)
    assert res.passed is False
    assert "AWS_SECRET_ACCESS_KEY" in res.detail


def test_workflow_validator_rejects_missing_oidc_id_token_permission(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str
) -> None:
    no_oidc = sdc_t08_s08_workflow_text.replace("id-token: write", "id-token: none")
    res = sdc_t08_s08_mod.validate_github_actions_workflow(no_oidc)
    assert res.passed is False
    assert "id-token: write" in res.detail


def test_workflow_validator_rejects_missing_uv_cache_or_trivy(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str
) -> None:
    no_cache = sdc_t08_s08_workflow_text.replace("enable-cache: true", "enable-cache: false")
    res_cache = sdc_t08_s08_mod.validate_github_actions_workflow(no_cache)
    assert res_cache.passed is False
    assert "enable-cache" in res_cache.detail

    no_trivy = sdc_t08_s08_workflow_text.replace("trivy", "scanner").replace("cyclonedx", "txt").replace("sbom", "out")
    res_trivy = sdc_t08_s08_mod.validate_github_actions_workflow(no_trivy)
    assert res_trivy.passed is False
    assert "Trivy" in res_trivy.detail


def test_workflow_validator_handles_malformed_yaml(sdc_t08_s08_mod: Any) -> None:
    res = sdc_t08_s08_mod.validate_github_actions_workflow("jobs:\n  bad: [unclosed")
    assert res.passed is False
    assert "Invalid YAML" in res.detail


def test_onnx_golden_evaluation_measures_real_f1_accuracy_and_p95_latency(
    sdc_t08_s08_mod: Any, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    metrics = sdc_t08_s08_mod.evaluate_onnx_model(
        sdc_t08_s08_artifacts["champion"],
        sdc_t08_s08_artifacts["x_golden"],
        sdc_t08_s08_artifacts["y_golden"],
        "champion-v1.0",
    )
    assert metrics.f1 >= 0.80
    assert metrics.accuracy >= 0.80
    assert metrics.p95_latency_ms > 0.0
    assert metrics.schema_contract_ok is True
    assert metrics.monotonic_risk_ok is True


def test_champion_vs_challenger_gate_promotes_good_and_blocks_degraded(
    sdc_t08_s08_mod: Any, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    champ = sdc_t08_s08_mod.evaluate_onnx_model(
        sdc_t08_s08_artifacts["champion"],
        sdc_t08_s08_artifacts["x_golden"],
        sdc_t08_s08_artifacts["y_golden"],
        "champion-v1.0",
    )
    good = sdc_t08_s08_mod.evaluate_onnx_model(
        sdc_t08_s08_artifacts["good"],
        sdc_t08_s08_artifacts["x_golden"],
        sdc_t08_s08_artifacts["y_golden"],
        "challenger-good",
    )
    bad = sdc_t08_s08_mod.evaluate_onnx_model(
        sdc_t08_s08_artifacts["bad"],
        sdc_t08_s08_artifacts["x_golden"],
        sdc_t08_s08_artifacts["y_golden"],
        "challenger-bad",
    )

    res_good = sdc_t08_s08_mod.gate_champion_vs_challenger(champ, good)
    res_bad = sdc_t08_s08_mod.gate_champion_vs_challenger(champ, bad)
    assert res_good.passed is True
    assert res_bad.passed is False
    assert "F1=" in res_bad.detail


def test_regression_gate_blocks_latency_sla_breach(
    sdc_t08_s08_mod: Any, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    champ = sdc_t08_s08_mod.evaluate_onnx_model(
        sdc_t08_s08_artifacts["champion"],
        sdc_t08_s08_artifacts["x_golden"],
        sdc_t08_s08_artifacts["y_golden"],
        "champion-v1.0",
    )
    slow = champ.model_copy(update={"model_version": "slow-rc1", "p95_latency_ms": 48.5})
    res = sdc_t08_s08_mod.gate_champion_vs_challenger(champ, slow, max_p95_ms=25.0)
    assert res.passed is False
    assert "exceeds SLA" in res.detail


def test_live_fastapi_asgi_smoke_probe_succeeds(
    sdc_t08_s08_mod: Any, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    res = sdc_t08_s08_mod.gate_live_http_smoke(sdc_t08_s08_artifacts["good"], "challenger-v1.1")
    assert res.passed is True, res.detail
    assert "/readyz=200" in res.detail
    assert "/v1/predict=200" in res.detail


def test_serving_app_returns_503_when_model_unloaded_and_422_on_nan(
    sdc_t08_s08_mod: Any, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    async def _exercise() -> tuple[int, int, int]:
        unready_app = sdc_t08_s08_mod.create_serving_app(None, "unloaded")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=unready_app), base_url="http://smoke.local"
        ) as c1:
            r_503 = await c1.get("/readyz")

        ready_app = sdc_t08_s08_mod.create_serving_app(sdc_t08_s08_artifacts["good"], "ready-v1")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ready_app), base_url="http://smoke.local"
        ) as c2:
            r_extra = await c2.post("/v1/predict", json={"features": [0.1, 1.0, 0.2, 0.3], "extra": 99})
            r_short = await c2.post("/v1/predict", json={"features": [0.1, 1.0]})
        return r_503.status_code, r_extra.status_code, r_short.status_code

    s_503, s_extra, s_short = asyncio.run(_exercise())
    assert s_503 == 503
    assert s_extra == 422
    assert s_short == 422


def test_full_ci_pipeline_short_circuits_on_regression_failure(
    sdc_t08_s08_mod: Any, sdc_t08_s08_workflow_text: str, sdc_t08_s08_artifacts: dict[str, Any]
) -> None:
    ok, trace, _, _ = sdc_t08_s08_mod.run_ci_gate_pipeline(
        yml_text=sdc_t08_s08_workflow_text,
        champion_onnx=sdc_t08_s08_artifacts["champion"],
        challenger_onnx=sdc_t08_s08_artifacts["bad"],
        challenger_version="bad-rc",
        x_golden=sdc_t08_s08_artifacts["x_golden"],
        y_golden=sdc_t08_s08_artifacts["y_golden"],
    )
    assert ok is False
    assert len(trace) == 2
    assert trace[0].passed is True
    assert trace[1].stage == "2_regression_gate"
    assert trace[1].passed is False


def test_station08_has_no_notebook_ipynb() -> None:
    station_dir = Path(__file__).resolve().parent.parent
    assert not (station_dir / "notebook.ipynb").exists()


def test_station08_cli_modes_succeed(sdc_t08_s08_mod: Any) -> None:
    assert sdc_t08_s08_mod.main(["--mode", "workflow"]) == 0
    assert sdc_t08_s08_mod.main(["--mode", "full"]) == 0
