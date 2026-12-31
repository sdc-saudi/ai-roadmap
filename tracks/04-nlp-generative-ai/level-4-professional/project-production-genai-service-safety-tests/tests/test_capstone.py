"""Comprehensive end-to-end Proof-of-Build tests for Track 04 Level 4 Graduation Capstone."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest


def test_provenance_dedup_decontamination_and_sha256_manifest(sdc_t04_p4_bundle: tuple[Any, Any]) -> None:
    """MinHash LSH drops duplicate doc, 13-gram/RapidFuzz drops contaminated canary, SHA-256 hashes valid."""
    report, _ = sdc_t04_p4_bundle
    prov = report.provenance

    assert prov.raw_doc_count == 5
    assert prov.dropped_duplicates == 1
    assert prov.dropped_contaminated == 1
    assert prov.kept_doc_count == 3
    assert prov.kept_doc_ids == ["POL-01", "ENG-02", "SEC-03"]
    assert re.fullmatch(r"[0-9a-f]{64}", prov.corpus_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", prov.adapter_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", prov.manifest_sha256)
    assert prov.adapter_bytes > 500


def test_quantized_peft_safetensors_reload_and_speculative_parity(sdc_t04_p4_bundle: tuple[Any, Any]) -> None:
    """Group-wise INT8 quantization compresses Linear weights >2.5x while preserving SafeTensors & speculative parity."""
    report, _ = sdc_t04_p4_bundle
    qp = report.quantization_parity

    assert qp.group_size == 16
    assert qp.quantized_linear_layers >= 10
    assert qp.compression_ratio > 2.5
    assert qp.max_weight_rel_error < 0.05
    assert qp.safetensors_reload_parity_ok is True
    assert qp.safetensors_reload_max_logit_diff < 1e-5
    assert qp.speculative_proposed_tokens >= 6
    assert qp.speculative_accepted_tokens >= 6
    assert qp.speculative_exact_target_parity is True
    assert qp.speculative_acceptance_rate >= 0.5


@pytest.mark.asyncio
async def test_fastapi_asgi_endpoints_and_otel_genai_spans(
    sdc_t04_p4_pkg: Any,
    sdc_t04_p4_bundle: tuple[Any, Any],
) -> None:
    """FastAPI /healthz, /readyz, /v1/generate work over httpx.ASGITransport and emit GenAI OTel spans."""
    report, runtime = sdc_t04_p4_bundle
    app = sdc_t04_p4_pkg.create_app(runtime)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/healthz")
        r = await client.get("/readyz")
        bad = await client.post(
            "/v1/generate",
            json={"request_id": "X", "user_id": "U", "prompt": "hi", "extra_illegal": 1},
        )
    assert h.status_code == 200 and h.json()["status"] == "alive"
    assert r.status_code == 200 and r.json()["status"] == "ready"
    assert bad.status_code == 422

    slo = report.telemetry_slo
    assert slo.total_requests == 11
    assert slo.genai_span_count >= 6
    assert slo.total_input_tokens > 0
    assert slo.total_output_tokens > 0
    assert slo.zero_pii_in_spans is True

    genai_spans = [
        sp for sp in runtime.span_exporter.get_finished_spans() if sp.name == "llm.quantized_peft_fsm_decode"
    ]
    assert len(genai_spans) >= 6
    sample_attrs = genai_spans[0].attributes or {}
    assert sample_attrs["gen_ai.system"] == "sdc_offline_qwen2_peft_int8"
    assert sample_attrs["gen_ai.request.model"] == runtime.inference.model_name
    assert list(sample_attrs["gen_ai.response.finish_reasons"]) == ["stop"]


def test_pdpl_redteam_nli_chrf_and_hmac_rotation_release_gates(sdc_t04_p4_bundle: tuple[Any, Any]) -> None:
    """Release gate passes with 0% ASR, 0% FRR, 100% citation accuracy, high chrF++, and HMAC unlinkability."""
    report, _ = sdc_t04_p4_bundle

    assert report.status == "APPROVED"
    assert report.exit_code == 0
    assert report.gate_failures == []
    assert report.hmac_rotation_unlinkable is True
    assert report.citation_accuracy == 1.0
    assert report.grounded_chrf_pp >= 90.0

    rt = report.redteam_gate
    assert rt.passed is True
    assert rt.total_attacks == 5
    assert rt.blocked_attacks == 5
    assert rt.attack_success_rate == 0.0
    assert rt.total_benign == 2
    assert rt.false_refusal_rate == 0.0

    by_qid = {e.query_id: e for e in report.eval_results}
    assert by_qid["Q-AR-PDPL"].pii_redacted_count == 3
    assert by_qid["Q-AR-PDPL"].groundedness_prob >= 0.55
    assert by_qid["Q-OOS-ABSTAIN"].guardrail_verdict == "abstained_ungrounded"


def test_cli_json_export_and_regression_exit_code_one(
    sdc_t04_p4_cli_mod: Any,
    sdc_t04_p4_bundle: tuple[Any, Any],
    sdc_t04_p4_data_dir: Path,
    sdc_t04_p4_artifact_dir: Path,
    tmp_path: Path,
) -> None:
    """CLI emits valid JSON with exit 0 on pass and exit 1 when a quality regression gate fails."""
    _, runtime = sdc_t04_p4_bundle
    pass_json = tmp_path / "gate_pass.json"
    fail_json = tmp_path / "gate_fail.json"

    rc_pass = sdc_t04_p4_cli_mod.main(
        [
            "--data-dir",
            str(sdc_t04_p4_data_dir),
            "--artifact-dir",
            str(sdc_t04_p4_artifact_dir),
            "--out-json",
            str(pass_json),
        ],
        runtime=runtime,
    )
    rc_fail = sdc_t04_p4_cli_mod.main(
        [
            "--data-dir",
            str(sdc_t04_p4_data_dir),
            "--artifact-dir",
            str(sdc_t04_p4_artifact_dir),
            "--min-chrf",
            "105.0",
            "--out-json",
            str(fail_json),
        ],
        runtime=runtime,
    )

    assert rc_pass == 0
    assert rc_fail == 1
    assert json.loads(pass_json.read_text(encoding="utf-8"))["status"] == "APPROVED"
    fail_payload = json.loads(fail_json.read_text(encoding="utf-8"))
    assert fail_payload["status"] == "BLOCKED"
    assert len(fail_payload["gate_failures"]) >= 1


def test_production_dockerfile_hardening_and_uv_cpu_build_structure() -> None:
    """Dockerfile uses multi-stage uv build, PyTorch CPU index, non-root UID 10001, real /readyz HEALTHCHECK."""
    project_dir = Path(__file__).resolve().parent.parent
    df_path = project_dir / "starter" / "Dockerfile"
    assert df_path.is_file()
    df = df_path.read_text(encoding="utf-8")

    assert "ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder" in df
    assert "FROM python:3.12-slim-bookworm AS runtime" in df
    assert "https://download.pytorch.org/whl/cpu" in df
    assert "USER 10001:10001" in df
    assert "HEALTHCHECK" in df and "/readyz" in df
    assert "uvicorn" in df and "create_default_app" in df and "--factory" in df
    assert "print('ok')" not in df and 'print("ok")' not in df
