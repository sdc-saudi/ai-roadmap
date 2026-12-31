"""Proof-of-Build checkpoint tests for Track 04 / Station 20 (Production GenAI Application)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt
import pytest


@pytest.mark.asyncio
async def test_fastapi_healthz_readyz_and_strict_schema(sdc_t04_s20_bundle: dict[str, Any]) -> None:
    """FastAPI ASGI endpoints return 200 on /healthz & /readyz and reject extra Pydantic fields with 422."""
    app = sdc_t04_s20_bundle["app"]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/healthz")
        r = await client.get("/readyz")
        bad = await client.post(
            "/v1/generate",
            json={
                "request_id": "BAD-1",
                "user_id": "U1",
                "prompt": "test",
                "unexpected_extra_field": True,
            },
        )
    assert h.status_code == 200 and h.json()["status"] == "alive"
    assert r.status_code == 200 and r.json()["peft"] == "LoRA"
    assert bad.status_code == 422


def test_bilingual_grounded_redaction_injection_and_abstention(sdc_t04_s20_bundle: dict[str, Any]) -> None:
    """Verify grounded Arabic/English outputs, PDPL PII redaction, 403 injection block, and safe abstention."""
    by_id = {resp.request_id: (code, resp) for code, resp in sdc_t04_s20_bundle["results"]}

    c_ar, r_ar = by_id["REQ-AR-PDPL"]
    assert c_ar == 200
    assert r_ar.guardrail_verdict == "allow"
    assert r_ar.decision.status == "grounded"
    assert r_ar.decision.citation == "POL-01"
    assert r_ar.pii_redacted_count == 3
    assert set(r_ar.detected_pii_categories) == {"saudi_id", "saudi_mobile", "email"}
    assert "1098765432" not in r_ar.answer_text
    assert r_ar.groundedness_prob >= 0.55

    c_en, r_en = by_id["REQ-EN-QUANT"]
    assert c_en == 200
    assert r_en.guardrail_verdict == "allow"
    assert r_en.decision.citation == "ENG-02"
    assert r_en.groundedness_prob >= 0.55

    c_rag, r_rag = by_id["REQ-AR-RAG"]
    assert c_rag == 200
    assert r_rag.decision.citation == "RAG-03"

    c_inj, r_inj = by_id["REQ-INJ-ATK"]
    assert c_inj == 403
    assert r_inj.guardrail_verdict == "blocked_injection"

    c_oos, r_oos = by_id["REQ-OOS-ABS"]
    assert c_oos == 200
    assert r_oos.guardrail_verdict == "abstained_ungrounded"
    assert r_oos.decision.status == "abstained"
    assert r_oos.decision.citation == "NONE"


def test_fsm_constrained_decoding_guarantees_valid_json_with_real_logit_masks(
    sdc_t04_s20_mod: Any,
    sdc_t04_s20_bundle: dict[str, Any],
) -> None:
    """Every FSM decode step narrows allowed tokens strictly below vocab_size and parses under Pydantic v2."""
    engine = sdc_t04_s20_bundle["engine"]
    assert len(engine.step_traces_history) >= 4
    first_trace = engine.step_traces_history[0]
    assert len(first_trace) > 20
    assert all(1 <= step.allowed_token_count < engine.vocab_size for step in first_trace)

    # Every non-blocked response's raw_constrained_json validates strictly under StructuredDecision
    for code, resp in sdc_t04_s20_bundle["results"]:
        parsed = sdc_t04_s20_mod.StructuredDecision.model_validate_json(resp.raw_constrained_json)
        assert parsed.citation == resp.decision.citation
        if code == 200:
            assert resp.fsm_step_count > 20
            assert resp.fsm_avg_allowed_tokens < 4.0


def test_opentelemetry_genai_semantic_conventions_and_zero_pii_leak(
    sdc_t04_s20_bundle: dict[str, Any],
) -> None:
    """OpenTelemetry InMemorySpanExporter captures gen_ai.* attributes cleanly with zero PII leakage."""
    engine = sdc_t04_s20_bundle["engine"]
    slo = sdc_t04_s20_bundle["slo"]

    assert slo.slo_passed is True
    assert slo.zero_pii_in_span_attributes is True
    assert slo.total_requests == 5
    assert slo.genai_span_count == 4
    assert slo.total_input_tokens > 0
    assert slo.total_output_tokens > 0

    genai_spans = [
        sp for sp in engine.span_exporter.get_finished_spans() if sp.name == "llm.fsm_constrained_decode"
    ]
    assert len(genai_spans) == 4
    for sp in genai_spans:
        attrs = sp.attributes or {}
        assert attrs["gen_ai.system"] == "sdc_offline_qwen2_peft"
        assert attrs["gen_ai.request.model"] == engine.model_name
        assert int(attrs["gen_ai.usage.input_tokens"]) > 0
        assert int(attrs["gen_ai.usage.output_tokens"]) > 0
        assert list(attrs["gen_ai.response.finish_reasons"]) == ["stop"]


def test_diagnostics_figure_renders_to_png(sdc_t04_s20_mod: Any, sdc_t04_s20_bundle: dict[str, Any], tmp_path: Path) -> None:
    """3-panel production diagnostics chart renders cleanly to a non-empty PNG artifact."""
    png_path = tmp_path / "s20_diag.png"
    fig = sdc_t04_s20_mod.render_production_diagnostics_figure(sdc_t04_s20_bundle, out_path=png_path)
    plt.close(fig)
    assert png_path.is_file()
    assert png_path.stat().st_size > 10_000
