"""Acceptance test suite (16 tests) for Track 08 / Level 1 Capstone (Dockerized Model API)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
import yaml


def test_pandera_contract_accepts_valid_and_rejects_corrupted_batches(
    sdc_t08_p1_pkg: Any,
) -> None:
    valid_df = pd.DataFrame(
        [
            {
                "debt_ratio": 0.45,
                "late_payments": 2.0,
                "income_norm": 0.3,
                "credit_utilization": 0.50,
                "region": "riyadh-1",
            }
        ]
    )
    out = sdc_t08_p1_pkg.validate_inference_dataframe(valid_df)
    assert len(out) == 1

    bad_df = valid_df.copy()
    bad_df.loc[0, "region"] = "invalid-region"
    bad_df.loc[0, "debt_ratio"] = np.nan
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_p1_pkg.validate_inference_dataframe(bad_df)


def test_onnx_export_is_deterministic_and_passes_sklearn_parity(
    sdc_t08_p1_pkg: Any, tmp_path: Path
) -> None:
    _, mpath_a, manifest_a, parity_a = sdc_t08_p1_pkg.train_and_export_onnx(tmp_path / "run_a", seed=42)
    _, _, manifest_b, _ = sdc_t08_p1_pkg.train_and_export_onnx(tmp_path / "run_b", seed=42)

    assert mpath_a.is_file()
    assert len(manifest_a.sha256) == 64
    assert manifest_a.sha256 == manifest_b.sha256
    assert parity_a.allclose is True
    assert parity_a.max_abs_diff <= 1e-5
    assert parity_a.label_agreement == 1.0


def test_capstone_model_is_region_invariant_and_directionally_monotonic(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any]
) -> None:
    pipeline, _, _, _ = sdc_t08_p1_artifact
    base = {
        "debt_ratio": 0.55,
        "late_payments": 3.0,
        "income_norm": 0.1,
        "credit_utilization": 0.60,
    }
    region_df = pd.DataFrame([{**base, "region": r} for r in sdc_t08_p1_pkg.ALLOWED_REGIONS])
    probs = pipeline.predict_proba(region_df)[:, 1]
    assert float(np.max(probs) - np.min(probs)) <= 1e-6

    low_risk = pd.DataFrame(
        [{"debt_ratio": 0.10, "late_payments": 0.0, "income_norm": 1.2, "credit_utilization": 0.15, "region": "riyadh-1"}]
    )
    high_risk = pd.DataFrame(
        [{"debt_ratio": 1.15, "late_payments": 7.0, "income_norm": -1.2, "credit_utilization": 0.90, "region": "riyadh-1"}]
    )
    assert pipeline.predict_proba(high_risk)[0, 1] > pipeline.predict_proba(low_risk)[0, 1]


@pytest.mark.asyncio
async def test_healthz_and_readyz_succeed_after_verified_lifespan(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any]
) -> None:
    _, manifest_path, manifest, _ = sdc_t08_p1_artifact
    app = sdc_t08_p1_pkg.create_model_api_app(manifest_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")

    assert h.status_code == 200
    assert h.json() == {"status": "alive"}
    assert r.status_code == 200
    assert r.json()["status"] == "ready"
    assert r.json()["model_version"] == manifest.model_version
    assert r.json()["warmed_up"] is True


@pytest.mark.asyncio
async def test_readyz_and_predict_fail_closed_503_when_manifest_missing(
    sdc_t08_p1_pkg: Any, tmp_path: Path
) -> None:
    app = sdc_t08_p1_pkg.create_model_api_app(tmp_path / "missing_manifest.json")

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            p = await client.post(
                "/v1/predict",
                json={
                    "request_id": "req-missing",
                    "instances": [
                        {
                            "debt_ratio": 0.4,
                            "late_payments": 1.0,
                            "income_norm": 0.5,
                            "credit_utilization": 0.3,
                            "region": "riyadh-1",
                        }
                    ],
                },
            )

    assert h.status_code == 200
    assert r.status_code == 503
    assert p.status_code == 503


@pytest.mark.asyncio
async def test_readyz_rejects_tampered_onnx_sha256_with_503(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any], tmp_path: Path
) -> None:
    _, manifest_path, manifest, _ = sdc_t08_p1_artifact
    tampered_dir = tmp_path / "tampered"
    shutil.copytree(manifest_path.parent, tampered_dir)

    onnx_file = tampered_dir / manifest.onnx_filename
    raw = onnx_file.read_bytes()
    onnx_file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))

    app = sdc_t08_p1_pkg.create_model_api_app(tampered_dir / "manifest.json")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            m = await client.get("/metrics")

    assert h.status_code == 200
    assert r.status_code == 503
    assert "SHA-256 tamper" in r.json()["detail"]
    assert "capstone_model_ready 0.0" in m.text


@pytest.mark.asyncio
async def test_v1_predict_returns_batch_predictions_and_prometheus_metrics(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any]
) -> None:
    _, manifest_path, _, _ = sdc_t08_p1_artifact
    app = sdc_t08_p1_pkg.create_model_api_app(manifest_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/predict",
                json={
                    "request_id": "batch-01",
                    "instances": [
                        {
                            "debt_ratio": 1.2,
                            "late_payments": 8.0,
                            "income_norm": -1.5,
                            "credit_utilization": 0.95,
                            "region": "riyadh-1",
                        },
                        {
                            "debt_ratio": 0.1,
                            "late_payments": 0.0,
                            "income_norm": 1.8,
                            "credit_utilization": 0.12,
                            "region": "dammam-1",
                        },
                    ],
                },
            )
            prom = await client.get("/metrics")

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "batch-01"
    assert body["batch_size"] == 2
    assert body["predictions"][0]["risk_probability"] > body["predictions"][1]["risk_probability"]
    assert body["predictions"][0]["risk_tier"] == "high"
    assert body["predictions"][1]["risk_tier"] == "low"

    assert prom.status_code == 200
    assert "capstone_api_requests_total" in prom.text
    assert "capstone_api_inference_seconds" in prom.text
    assert "capstone_model_ready 1.0" in prom.text


@pytest.mark.asyncio
async def test_v1_predict_rejects_extra_fields_and_invalid_region_with_422(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any]
) -> None:
    _, manifest_path, _, _ = sdc_t08_p1_artifact
    app = sdc_t08_p1_pkg.create_model_api_app(manifest_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            extra_resp = await client.post(
                "/v1/predict",
                json={
                    "request_id": "bad-extra",
                    "unknown_field": 123,
                    "instances": [
                        {
                            "debt_ratio": 0.4,
                            "late_payments": 1.0,
                            "income_norm": 0.2,
                            "credit_utilization": 0.4,
                            "region": "riyadh-1",
                        }
                    ],
                },
            )
            bad_region_resp = await client.post(
                "/v1/predict",
                json={
                    "request_id": "bad-region",
                    "instances": [
                        {
                            "debt_ratio": 0.4,
                            "late_payments": 1.0,
                            "income_norm": 0.2,
                            "credit_utilization": 0.4,
                            "region": "not-in-pandera-enum",
                        }
                    ],
                },
            )

    assert extra_resp.status_code == 422
    assert bad_region_resp.status_code == 422


@pytest.mark.asyncio
async def test_v1_predict_offloads_onnx_via_asyncio_to_thread(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, manifest_path, _, _ = sdc_t08_p1_artifact
    app = sdc_t08_p1_pkg.create_model_api_app(manifest_path)
    calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/predict",
                json={
                    "request_id": "thread-check",
                    "instances": [
                        {
                            "debt_ratio": 0.5,
                            "late_payments": 2.0,
                            "income_norm": 0.0,
                            "credit_utilization": 0.5,
                            "region": "jeddah-1",
                        }
                    ],
                },
            )

    assert resp.status_code == 200
    assert "_run_ort_inference" in calls


@pytest.mark.asyncio
async def test_isolated_prometheus_registries_support_parallel_app_instances(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_artifact: tuple[Any, Path, Any, Any]
) -> None:
    _, manifest_path, _, _ = sdc_t08_p1_artifact
    app_a = sdc_t08_p1_pkg.create_model_api_app(manifest_path)
    app_b = sdc_t08_p1_pkg.create_model_api_app(manifest_path)
    assert app_a.state.prometheus_registry is not app_b.state.prometheus_registry


def test_starter_pyproject_has_pep735_dependency_groups(sdc_t08_p1_starter_dir: Path) -> None:
    pyproject_path = sdc_t08_p1_starter_dir / "pyproject.toml"
    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = set(parsed["project"]["dependencies"])
    assert any(d.startswith("fastapi") for d in deps)
    assert any(d.startswith("onnxruntime") for d in deps)
    assert any(d.startswith("pandera") for d in deps)
    assert "dependency-groups" in parsed and "dev" in parsed["dependency-groups"]


def test_starter_dockerfile_and_dockerignore_pass_security_and_uv_audit(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_starter_dir: Path
) -> None:
    assert not (sdc_t08_p1_starter_dir / "Dockerfile.reference").exists()
    df_text = (sdc_t08_p1_starter_dir / "Dockerfile").read_text(encoding="utf-8")
    ignore_text = (sdc_t08_p1_starter_dir / ".dockerignore").read_text(encoding="utf-8")

    assert sdc_t08_p1_pkg.audit_dockerfile(df_text) == []
    assert sdc_t08_p1_pkg.audit_dockerignore(ignore_text) == []
    assert "USER 10001:10001" in df_text
    assert 'CMD ["uvicorn"' in df_text
    assert "/readyz" in df_text


def test_dockerfile_auditor_rejects_legacy_requirements_and_fake_healthcheck(
    sdc_t08_p1_pkg: Any,
) -> None:
    fake_probe = "print(" + "'ok'" + ")"
    bad_df = (
        "FROM python:3.12-alpine\n"
        "COPY requirements.txt .\n"
        "RUN pip install -r requirements.txt\n"
        f'HEALTHCHECK CMD python -c "{fake_probe}"\n'
        "CMD uvicorn model_api:app\n"
    )
    issues = sdc_t08_p1_pkg.audit_dockerfile(bad_df)
    assert len(issues) >= 5
    assert any("requirements.txt" in msg for msg in issues)
    assert any("HEALTHCHECK" in msg for msg in issues)


def test_starter_compose_yaml_is_valid_and_hardened(
    sdc_t08_p1_pkg: Any, sdc_t08_p1_starter_dir: Path
) -> None:
    compose_text = (sdc_t08_p1_starter_dir / "compose.yaml").read_text(encoding="utf-8")
    parsed = yaml.safe_load(compose_text)
    assert "model-api" in parsed["services"]
    assert parsed["services"]["model-api"]["read_only"] is True
    assert sdc_t08_p1_pkg.audit_compose_yaml(compose_text) == []
    assert sdc_t08_p1_pkg.audit_container_bundle(sdc_t08_p1_starter_dir).ok is True


def test_train_export_onnx_cli_entrypoint_exports_to_tmp_path(
    sdc_t08_p1_starter_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "cli_artifacts"
    proc = subprocess.run(
        [sys.executable, str(sdc_t08_p1_starter_dir / "train_export_onnx.py"), "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "credit_risk_model.onnx").is_file()
    assert (out_dir / "manifest.json").is_file()


def test_model_api_main_entrypoint_succeeds(sdc_t08_p1_starter_dir: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(sdc_t08_p1_starter_dir / "model_api.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Level 1 Capstone (Dockerized Model API) verification passed!" in proc.stdout
