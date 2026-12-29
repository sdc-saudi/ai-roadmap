"""Acceptance test suite for Track 08 / Level 4 Graduation Capstone: Scalable Model Serving Platform."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml

CAPSTONE_DIR = Path(__file__).resolve().parent.parent
STARTER_DIR = CAPSTONE_DIR / "starter"


@pytest.mark.asyncio
async def test_healthz_readyz_and_isolated_prometheus_metrics(sdc_t08_p4_shared_app: Any) -> None:
    async with sdc_t08_p4_shared_app.router.lifespan_context(sdc_t08_p4_shared_app):
        transport = httpx.ASGITransport(app=sdc_t08_p4_shared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            m = await client.get("/metrics")
            assert h.status_code == 200 and h.json()["status"] == "alive"
            assert r.status_code == 200
            r_body = r.json()
            assert r_body["ready"] is True
            assert r_body["champion_version"] == "1"
            assert r_body["challenger_version"] == "2"
            assert m.status_code == 200
            assert "ml_platform_requests_total" in m.text


@pytest.mark.asyncio
async def test_onnx_predict_sticky_canary_shadow_and_pdpl_scrubbing(sdc_t08_p4_shared_app: Any) -> None:
    async with sdc_t08_p4_shared_app.router.lifespan_context(sdc_t08_p4_shared_app):
        transport = httpx.ASGITransport(app=sdc_t08_p4_shared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            # Verify sticky routing determinism across repeated calls for the same user_id
            variants_seen: set[str] = set()
            shadow_seen = False
            for idx in range(25):
                uid = f"user-sticky-{idx}"
                payload = {
                    "request_id": f"req-{idx}",
                    "user_id": uid,
                    "features": [65.0, 0.32, 9.0, 1.0],
                    "note": "phone +966512345678 id 1098765432 trace 0123456789abcdef0123456789abcdef key sk-live-secret987654321",
                }
                resp1 = await client.post("/v1/predict", json=payload)
                resp2 = await client.post("/v1/predict", json=payload)
                assert resp1.status_code == 200 and resp2.status_code == 200
                b1, b2 = resp1.json(), resp2.json()
                assert b1["routed_alias"] == b2["routed_alias"]
                assert 0.0 <= b1["default_probability"] <= 1.0
                variants_seen.add(b1["routed_alias"])
                if b1["shadow_executed"]:
                    shadow_seen = True
                    assert b1["shadow_prob_delta"] is not None
                # Hex-safe PDPL & secret scrubbing check
                assert "+966512345678" not in b1["scrubbed_note"]
                assert "1098765432" not in b1["scrubbed_note"]
                assert "sk-live-secret987654321" not in b1["scrubbed_note"]
                assert "0123456789abcdef0123456789abcdef" in b1["scrubbed_note"]

            assert variants_seen == {"champion", "challenger"}
            assert shadow_seen is True


@pytest.mark.asyncio
async def test_canary_auto_rollback_on_slo_error_breach(sdc_t08_p4_app: Any) -> None:
    """Injecting simulated canary errors triggers automatic rollback to 0% while serving safe @champion fallback."""
    async with sdc_t08_p4_app.router.lifespan_context(sdc_t08_p4_app):
        # Find a deterministic user_id that maps into the canary bucket (< 30)
        canary_user = next(
            f"canary-probe-{i}"
            for i in range(200)
            if sdc_t08_p4_app.state.router.sticky_bucket(f"canary-probe-{i}") < 30
        )
        transport = httpx.ASGITransport(app=sdc_t08_p4_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            rolled_back_seen = False
            for step in range(4):
                resp = await client.post(
                    "/v1/predict",
                    json={
                        "request_id": f"err-{step}",
                        "user_id": canary_user,
                        "features": [50.0, 0.55, 4.0, 2.0],
                        "simulate_canary_error": True,
                    },
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["routed_alias"] == "champion"  # Safe fallback served
                if body["canary_rolled_back"]:
                    rolled_back_seen = True

            assert rolled_back_seen is True
            assert sdc_t08_p4_app.state.router.canary_pct == 0
            assert sdc_t08_p4_app.state.router.rolled_back is True


@pytest.mark.asyncio
async def test_sse_chat_completions_emits_gen_ai_otel_spans_and_redacts_pii(sdc_t08_p4_shared_app: Any) -> None:
    async with sdc_t08_p4_shared_app.router.lifespan_context(sdc_t08_p4_shared_app):
        transport = httpx.ASGITransport(app=sdc_t08_p4_shared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-8b-instruct-fp8",
                    "messages": [{"role": "user", "content": "Review customer user@example.sa phone 0551234567"}],
                    "max_tokens": 5,
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            assert len(lines) == 6  # 5 token chunks + [DONE]

            spans = sdc_t08_p4_shared_app.state.telemetry.exported_spans()
            genai_spans = [s for s in spans if s["name"] == "gen_ai.chat.completions"]
            assert len(genai_spans) == 1
            attrs = genai_spans[0]["attributes"]
            assert attrs["gen_ai.request.model"] == "qwen3-8b-instruct-fp8"
            assert attrs["gen_ai.usage.output_tokens"] == 5
            assert attrs["gen_ai.server.time_to_first_token_ms"] >= 0.0
            assert attrs["gen_ai.server.time_per_output_token_ms"] >= 0.0
            assert "0551234567" not in attrs["gen_ai.prompt.scrubbed_preview"]
            assert "user@example.sa" not in attrs["gen_ai.prompt.scrubbed_preview"]


@pytest.mark.asyncio
async def test_drift_endpoint_detects_healthy_vs_critical_and_updates_prometheus(sdc_t08_p4_shared_app: Any) -> None:
    rng = np.random.default_rng(123)
    ref = rng.normal(0.35, 0.08, size=600).tolist()
    healthy_prod = rng.normal(0.35, 0.08, size=600).tolist()
    drifted_prod = rng.normal(0.75, 0.10, size=600).tolist()

    async with sdc_t08_p4_shared_app.router.lifespan_context(sdc_t08_p4_shared_app):
        transport = httpx.ASGITransport(app=sdc_t08_p4_shared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            r_ok = (
                await client.post(
                    "/v1/drift/evaluate",
                    json={"feature_name": "debt_ratio", "reference_values": ref, "production_values": healthy_prod},
                )
            ).json()
            r_crit = (
                await client.post(
                    "/v1/drift/evaluate",
                    json={"feature_name": "debt_ratio", "reference_values": ref, "production_values": drifted_prod},
                )
            ).json()
            metrics_text = (await client.get("/metrics")).text

            assert r_ok["status"] == "HEALTHY"
            assert r_crit["status"] == "CRITICAL"
            assert r_crit["psi"] >= 0.25
            assert 'ml_platform_feature_drift_psi{feature="debt_ratio"}' in metrics_text


@pytest.mark.asyncio
async def test_release_gate_blocks_violations_and_promotes_verified_challenger(sdc_t08_p4_app: Any) -> None:
    async with sdc_t08_p4_app.router.lifespan_context(sdc_t08_p4_app):
        transport = httpx.ASGITransport(app=sdc_t08_p4_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            blocked = (
                await client.post(
                    "/v1/release/gate",
                    json={
                        "candidate_version": "2",
                        "prod_f1": 0.92,
                        "candidate_f1": 0.88,
                        "critical_cves": 1,
                        "baseline_psi": 0.18,
                        "ks_statistic": 0.15,
                        "pdpl_region": "us-east-1",
                        "rollback_target_version": "1",
                        "promote_if_approved": True,
                    },
                )
            ).json()
            assert blocked["decision"] == "BLOCK"
            assert blocked["promoted_to_champion"] is False
            assert blocked["champion_version"] == "1"
            assert {
                "golden_eval_regression",
                "trivy_critical_cves",
                "drift_threshold_exceeded",
                "pdpl_residency_violation",
            }.issubset(set(blocked["blockers"]))

            approved = (
                await client.post(
                    "/v1/release/gate",
                    json={
                        "candidate_version": "2",
                        "prod_f1": 0.91,
                        "candidate_f1": 0.93,
                        "critical_cves": 0,
                        "baseline_psi": 0.04,
                        "ks_statistic": 0.05,
                        "pdpl_region": "me-central-1",
                        "rollback_target_version": "1",
                        "promote_if_approved": True,
                    },
                )
            ).json()
            assert approved["decision"] == "APPROVE"
            assert approved["artifact_sha256_verified"] is True
            assert approved["promoted_to_champion"] is True
            assert approved["champion_version"] == "2"
            assert approved["rollback_version"] == "1"


@pytest.mark.asyncio
async def test_release_gate_blocks_tampered_safetensors_artifact(sdc_t08_p4_app: Any) -> None:
    async with sdc_t08_p4_app.router.lifespan_context(sdc_t08_p4_app):
        # Tamper with 1 byte of challenger's weights.safetensors
        ver_dir = sdc_t08_p4_app.state.registry._version_dirs["2"]
        st_file = ver_dir / "weights.safetensors"
        raw = bytearray(st_file.read_bytes())
        raw[-1] ^= 0xFF
        st_file.write_bytes(bytes(raw))

        transport = httpx.ASGITransport(app=sdc_t08_p4_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test.local") as client:
            res = (
                await client.post(
                    "/v1/release/gate",
                    json={
                        "candidate_version": "2",
                        "prod_f1": 0.90,
                        "candidate_f1": 0.94,
                        "critical_cves": 0,
                        "baseline_psi": 0.02,
                        "ks_statistic": 0.03,
                        "pdpl_region": "me-central-1",
                        "rollback_target_version": "1",
                        "promote_if_approved": True,
                    },
                )
            ).json()
            assert res["decision"] == "BLOCK"
            assert res["artifact_sha256_verified"] is False
            assert "artifact_safetensors_sha256_integrity" in res["blockers"]


def test_hex_safe_pdpl_scrubber_preserves_otel_trace_and_sha256(sdc_t08_p4_pkg: Any) -> None:
    scrub = sdc_t08_p4_pkg.telemetry.scrub_pdpl_and_secrets
    trace_id = "abcdef01234567891098765432fedcba"
    sha_hex = "1234567890" * 6 + "abcd"
    msg = f"trace={trace_id} sha={sha_hex} nid=1098765432 phone=+966501234567 key=sk-prod-1234567890ab"
    out = scrub(msg)
    assert trace_id in out
    assert sha_hex in out
    assert "1098765432" not in out.replace(trace_id, "")
    assert "+966501234567" not in out
    assert "sk-prod-1234567890ab" not in out


def test_dockerfile_follows_production_hardening_standards() -> None:
    df = (STARTER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in df and "AS runtime" in df
    assert "--frozen" in df and "--no-dev" in df
    assert "USER 10001:10001" in df
    assert "/readyz" in df and "HEALTHCHECK" in df
    assert 'CMD ["uvicorn"' in df
    assert ":latest" not in df
    assert (STARTER_DIR / ".dockerignore").is_file()


def test_compose_yaml_defines_four_pinned_services_with_healthchecks() -> None:
    doc = yaml.safe_load((STARTER_DIR / "compose.yaml").read_text(encoding="utf-8"))
    services = doc["services"]
    assert {"api", "mlflow", "prometheus", "grafana"}.issubset(services.keys())
    for name, cfg in services.items():
        img = str(cfg.get("image", ""))
        assert img and not img.endswith(":latest"), f"{name} must use a pinned image tag"
        assert "healthcheck" in cfg, f"{name} missing healthcheck"


def test_prometheus_rules_and_grafana_dashboard_are_valid() -> None:
    rules = yaml.safe_load((STARTER_DIR / "monitoring" / "prometheus-rules.yaml").read_text(encoding="utf-8"))
    assert rules["apiVersion"] == "monitoring.coreos.com/v1"
    assert rules["kind"] == "PrometheusRule"
    alerts = [r for g in rules["spec"]["groups"] for r in g["rules"] if "alert" in r]
    assert len(alerts) == 2
    for alert in alerts:
        assert " and " in " ".join(alert["expr"].lower().split())

    dash = json.loads((STARTER_DIR / "monitoring" / "grafana-dashboard.json").read_text(encoding="utf-8"))
    assert len(dash["panels"]) >= 4
    titles = " ".join(p["title"].lower() for p in dash["panels"])
    assert "latency" in titles and "burn" in titles and "drift" in titles and "token" in titles


def test_locustfile_is_ast_valid_and_targets_predict_and_chat() -> None:
    src = (STARTER_DIR / "locustfile.reference.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "/v1/predict" in src
    assert "/v1/chat/completions" in src


def test_adr_and_pyproject_exist_and_use_pep735_groups() -> None:
    pyproject = (STARTER_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in pyproject
    adr = (STARTER_DIR / "adr_pdpl_finops.md").read_text(encoding="utf-8")
    assert "PDPL" in adr and "FinOps" in adr


def test_no_stray_mlruns_or_mlflow_db_in_capstone_tree() -> None:
    assert not (CAPSTONE_DIR / "mlruns").exists()
    assert not (STARTER_DIR / "mlruns").exists()
    assert list(CAPSTONE_DIR.rglob("mlflow*.db")) == []
