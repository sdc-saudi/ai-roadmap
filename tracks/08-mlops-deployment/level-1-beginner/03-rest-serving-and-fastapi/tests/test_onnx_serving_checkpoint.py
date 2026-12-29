"""Deterministic Proof-of-Build checkpoint tests for Track 08 / Station 03."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest


def test_onnx_export_creates_verified_artifact_and_manifest(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, manifest = sdc_t08_s03_artifact
    onnx_path = manifest_path.parent / manifest.onnx_filename
    assert manifest_path.is_file()
    assert onnx_path.is_file()
    assert onnx_path.stat().st_size > 100
    assert sdc_t08_s03_mod.compute_sha256(onnx_path) == manifest.sha256
    assert manifest.eval_accuracy >= 0.85


def test_sklearn_and_onnxruntime_numerical_parity(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    pipeline, manifest_path, manifest = sdc_t08_s03_artifact
    x_eval, _ = sdc_t08_s03_mod.generate_synthetic_risk_dataset(n_samples=80, seed=123)
    report = sdc_t08_s03_mod.verify_sklearn_onnx_parity(
        pipeline,
        manifest_path.parent / manifest.onnx_filename,
        x_eval,
        atol=1e-5,
    )
    assert report.allclose is True
    assert report.max_abs_diff <= 1e-5
    assert report.label_agreement == 1.0
    assert report.samples_checked == 80


async def test_healthz_and_readyz_succeed_after_lifespan_warmup(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, manifest = sdc_t08_s03_artifact
    app = sdc_t08_s03_mod.create_serving_app(manifest_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            h = await client.get("/healthz")
            r = await client.get("/readyz")
            assert h.status_code == 200
            assert h.json() == {"status": "alive"}
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "ready"
            assert body["model_version"] == manifest.model_version
            assert body["artifact_sha256_prefix"] == manifest.sha256[:12]
            assert body["warmed_up"] is True


async def test_readyz_and_predict_return_503_when_manifest_missing(
    sdc_t08_s03_mod: Any, tmp_path: Path
) -> None:
    app = sdc_t08_s03_mod.create_serving_app(tmp_path / "does_not_exist.json")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/healthz")).status_code == 200
            ready = await client.get("/readyz")
            pred = await client.post("/v1/predict", json={"instances": [[0.1, 0.2, 0.3, 0.4]]})
            assert ready.status_code == 503
            assert pred.status_code == 503


async def test_readyz_returns_503_when_onnx_sha256_is_tampered(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, manifest = sdc_t08_s03_artifact
    onnx_path = manifest_path.parent / manifest.onnx_filename
    original = onnx_path.read_bytes()
    onnx_path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))

    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/healthz")).status_code == 200
            ready = await client.get("/readyz")
            assert ready.status_code == 503
            assert "SHA-256 mismatch" in ready.json()["detail"]
            metrics = await client.get("/metrics")
            assert "ml_model_ready 0.0" in metrics.text


async def test_batched_predict_returns_valid_probabilities_and_matches_sklearn(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    pipeline, manifest_path, manifest = sdc_t08_s03_artifact
    batch = [
        [2.5, 2.0, 2.2, -1.8],
        [-2.0, -1.8, -2.1, 2.0],
        [0.1, -0.2, 0.3, 0.0],
    ]
    expected_probs = pipeline.predict_proba(np.asarray(batch, dtype=np.float32))[:, 1]

    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/predict", json={"instances": batch})
            assert resp.status_code == 200
            data = resp.json()
            assert data["model_version"] == manifest.model_version
            assert data["batch_size"] == 3
            assert data["inference_latency_ms"] >= 0.0
            for item, exp_p in zip(data["predictions"], expected_probs, strict=True):
                assert item["label"] in (0, 1)
                assert abs(item["risk_probability"] - float(exp_p)) <= 1e-4
            assert data["predictions"][0]["label"] == 1
            assert data["predictions"][1]["label"] == 0


async def test_predict_rejects_extra_fields_with_422(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/predict",
                json={"instances": [[0.1, 0.2, 0.3, 0.4]], "unexpected_flag": True},
            )
            assert resp.status_code == 422


async def test_predict_rejects_wrong_feature_count_and_empty_batch_with_422(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_empty = await client.post("/v1/predict", json={"instances": []})
            r_short = await client.post("/v1/predict", json={"instances": [[0.1, 0.2]]})
            assert r_empty.status_code == 422
            assert r_short.status_code == 422


def test_pydantic_request_model_rejects_non_finite_values(sdc_t08_s03_mod: Any) -> None:
    with pytest.raises(ValueError, match="finite"):
        sdc_t08_s03_mod.PredictRequest(instances=[[0.1, float("nan"), 0.3, 0.4]])
    with pytest.raises(ValueError, match="finite"):
        sdc_t08_s03_mod.PredictRequest(instances=[[0.1, 0.2, float("inf"), 0.4]])


async def test_predict_runs_inference_off_event_loop_via_to_thread(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    to_thread_calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(sdc_t08_s03_mod.asyncio, "to_thread", _spy_to_thread)

    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/predict", json={"instances": [[0.5, 0.5, 0.5, -0.5]]})
            assert resp.status_code == 200
    assert "_run_ort_batch" in to_thread_calls


async def test_prometheus_metrics_exposes_counter_histogram_and_gauge(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.get("/healthz")
            await client.post("/v1/predict", json={"instances": [[1.0, 0.5, 0.8, -0.5]]})
            resp = await client.get("/metrics")
            assert resp.status_code == 200
            body = resp.text
            assert 'ml_inference_requests_total{endpoint="/v1/predict",status="200"} 1.0' in body
            assert 'ml_inference_latency_seconds_count{endpoint="/v1/predict"} 1.0' in body
            assert "ml_model_ready 1.0" in body


async def test_isolated_prometheus_registries_allow_parallel_app_instances(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    app1 = sdc_t08_s03_mod.create_serving_app(manifest_path)
    app2 = sdc_t08_s03_mod.create_serving_app(manifest_path)
    assert app1.state.prometheus_registry is not app2.state.prometheus_registry

    async with app1.router.lifespan_context(app1), app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://a1") as c1:
            await c1.post("/v1/predict", json={"instances": [[0.2, 0.2, 0.2, 0.2]]})
            m1 = (await c1.get("/metrics")).text
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://a2") as c2:
            m2 = (await c2.get("/metrics")).text
    assert 'ml_inference_requests_total{endpoint="/v1/predict",status="200"} 1.0' in m1
    assert 'ml_inference_requests_total{endpoint="/v1/predict",status="200"}' not in m2


async def test_concurrent_predict_requests_complete_cleanly(
    sdc_t08_s03_mod: Any, sdc_t08_s03_artifact: tuple[Any, Path, Any]
) -> None:
    _pipeline, manifest_path, _manifest = sdc_t08_s03_artifact
    app = sdc_t08_s03_mod.create_serving_app(manifest_path)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            tasks = [
                client.post("/v1/predict", json={"instances": [[float(i), 0.5, 0.2, -0.3]]})
                for i in range(6)
            ]
            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)


def test_station03_main_entrypoint_succeeds(sdc_t08_s03_mod: Any) -> None:
    assert sdc_t08_s03_mod.main() == 0
