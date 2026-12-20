"""Proof-of-Build checkpoint tests for Track 01 / Station 03b (Evaluation Datasets & Regression)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_golden_jsonl_loader_validates_12_bilingual_records_and_abstention_invariants(
    eval_mod: Any, golden_dataset_path: Path
) -> None:
    """JSONL loader must parse 12+ bilingual records and enforce Pydantic v2 abstention invariants."""
    records = eval_mod.load_golden_dataset(golden_dataset_path)
    assert len(records) == 12

    langs = {r.language for r in records}
    assert langs == {"ar", "en", "mixed"}

    abstain_records = [r for r in records if r.must_abstain]
    in_domain_records = [r for r in records if not r.must_abstain]
    assert len(abstain_records) == 3
    assert len(in_domain_records) == 9

    # Reject must_abstain=True with expected_doc_ids
    with pytest.raises(ValidationError):
        eval_mod.GoldenEvalRecord(
            case_id="BAD-01",
            language="ar",
            domain="out_of_domain",
            query="سؤال خارج النطاق تماماً",
            expected_doc_ids=["KB-01"],
            graded_relevance={"KB-01": 3},
            must_abstain=True,
        )

    # Reject out-of-range relevance grade > 3
    with pytest.raises(ValidationError):
        eval_mod.GoldenEvalRecord(
            case_id="BAD-02",
            language="en",
            domain="api_ops",
            query="Valid English query?",
            expected_doc_ids=["KB-01"],
            graded_relevance={"KB-01": 5},
            must_abstain=False,
        )


def test_retrieval_metrics_hit_recall_mrr_and_graded_ndcg_with_numpy(eval_mod: Any) -> None:
    """Verify exact Hit@K, Recall@K, MRR, and graded NDCG@K math plus duplicate-ID protection."""
    # Hand-computed graded NDCG@3: grades = {D1: 3, D2: 2, D3: 1}
    # Retrieved order: [D2, D1, D3] -> gains = [3, 7, 1], discounts = [log2(2), log2(3), log2(4)]
    expected_dcg = (2**2 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    expected_idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    expected_ndcg = expected_dcg / expected_idcg

    graded = {"D1": 3, "D2": 2, "D3": 1}
    actual_ndcg = eval_mod.compute_ndcg_at_k(["D2", "D1", "D3"], graded, k=3)
    assert actual_ndcg == pytest.approx(expected_ndcg, rel=1e-6)

    # Duplicate doc IDs must be deduplicated so repeating D1 cannot game NDCG@3 > 1.0
    dup_ndcg = eval_mod.compute_ndcg_at_k(["D1", "D1", "D1"], graded, k=3)
    assert dup_ndcg < 1.0
    assert dup_ndcg == pytest.approx(((2**3 - 1) / math.log2(2)) / expected_idcg, rel=1e-6)

    records = [
        eval_mod.GoldenEvalRecord(
            case_id="M1",
            language="en",
            domain="api_ops",
            query="Query one for retrieval",
            expected_doc_ids=["D1", "D2"],
            graded_relevance={"D1": 3, "D2": 2},
        ),
        eval_mod.GoldenEvalRecord(
            case_id="M2",
            language="ar",
            domain="billing",
            query="استعلام ثاني للاسترجاع",
            expected_doc_ids=["D3"],
            graded_relevance={"D3": 3},
        ),
    ]
    outputs_by_id = {
        "M1": eval_mod.CandidateRunOutput(
            case_id="M1", retrieved_doc_ids=["D9", "D1", "D2"], latency_ms=100.0, cost_usd=0.001
        ),
        "M2": eval_mod.CandidateRunOutput(
            case_id="M2", retrieved_doc_ids=["D3", "D9", "D8"], latency_ms=100.0, cost_usd=0.001
        ),
    }
    metrics = eval_mod.compute_retrieval_metrics(records, outputs_by_id, k=3)
    assert metrics["hit_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == pytest.approx((0.5 + 1.0) / 2.0, abs=1e-4)
    assert 0.7 < metrics["ndcg_at_k"] < 1.0


def test_deterministic_assertions_catch_schema_field_abstention_latency_and_cost_failures(
    eval_mod: Any,
) -> None:
    """Code-based deterministic assertions must independently flag schema, field, abstention, latency, and cost errors."""
    records = [
        eval_mod.GoldenEvalRecord(
            case_id="A1",
            language="ar",
            domain="security",
            query="تدوير مفاتيح API؟",
            expected_fields={"category": "security", "priority": "high"},
            expected_doc_ids=["KB-02"],
            graded_relevance={"KB-02": 3},
        ),
        eval_mod.GoldenEvalRecord(
            case_id="A2",
            language="en",
            domain="out_of_domain",
            query="Price of flights to Abha?",
            must_abstain=True,
        ),
    ]
    outputs_by_id = {
        "A1": eval_mod.CandidateRunOutput(
            case_id="A1",
            retrieved_doc_ids=["KB-02"],
            extracted_fields={"category": "security", "priority": "low"},  # wrong field
            schema_valid=False,
            abstained=False,
            latency_ms=2200.0,  # over ceiling
            cost_usd=0.05,  # over ceiling
        ),
        "A2": eval_mod.CandidateRunOutput(
            case_id="A2",
            retrieved_doc_ids=["KB-01"],
            schema_valid=True,
            abstained=False,  # hallucinated instead of abstaining
            latency_ms=200.0,
            cost_usd=0.001,
        ),
    }
    res = {
        r.case_id: r
        for r in eval_mod.evaluate_deterministic_assertions(
            records, outputs_by_id, max_latency_ms=1500.0, max_cost_usd=0.01
        )
    }
    assert res["A1"].schema_valid is False
    assert res["A1"].exact_field_match is False
    assert res["A1"].latency_ok is False
    assert res["A1"].cost_ok is False
    assert res["A1"].passed_all is False

    assert res["A2"].abstention_correct is False
    assert res["A2"].passed_all is False


def test_llm_judge_dual_mode_vcr_cassette_consistent_winner(
    eval_mod: Any, judge_cassette_path: Path
) -> None:
    """Calibrated LLM-as-a-Judge must send strict JSON Schema over httpx and preserve consistent winner across swaps."""
    with eval_mod.recorded_judge_vcr(judge_cassette_path) as router:
        judge = eval_mod.RubricLLMJudge(api_key="vcr-offline-cassette-key")
        audit = judge.evaluate_with_position_swap(
            pair_id="PAIR-CONSISTENT-01",
            query="كل كم يوم يجب تدوير مفاتيح API؟",
            reference_facts="كل 30 يوماً وإلغاء غير المستخدمة بعد 14 يوماً.",
            candidate_a="كل 30 يوماً.",
            candidate_b="كل 30 يوماً وتُلغى غير المستخدمة تلقائياً بعد 14 يوماً.",
        )
        assert audit.consistent is True
        assert audit.position_biased is False
        assert audit.forward_winner == "B"
        assert audit.swapped_winner_mapped == "B"
        assert audit.final_winner == "B"
        assert audit.avg_score_b > audit.avg_score_a

        # Confirm two real httpx POST calls occurred with strict schema and Order tags AB then BA
        assert len(router.calls) == 2
        req1 = json.loads(router.calls[0].request.content.decode("utf-8"))
        req2 = json.loads(router.calls[1].request.content.decode("utf-8"))
        assert req1["text"]["format"]["strict"] is True
        assert "Order: AB" in req1["input"][1]["content"]
        assert "Order: BA" in req2["input"][1]["content"]


def test_position_swap_mitigation_detects_first_position_bias_and_forces_tie(
    eval_mod: Any, judge_cassette_path: Path
) -> None:
    """When a judge picks Option A in both (A, B) and (B, A), swap audit must flag position_biased and output 'tie'."""
    with eval_mod.recorded_judge_vcr(judge_cassette_path):
        judge = eval_mod.RubricLLMJudge(api_key="vcr-offline-cassette-key")
        audit = judge.evaluate_with_position_swap(
            pair_id="PAIR-POSBIAS-02",
            query="كيف أجمد حسابي مؤقتاً؟",
            reference_facts="حتى 60 يوماً دون فقدان البيانات.",
            candidate_a="يمكنك تجميد الحساب حتى 60 يوماً.",
            candidate_b="يتيح النظام إيقاف الاشتراك مؤقتاً لمدة 60 يوماً.",
        )
        assert audit.forward_winner == "A"
        assert audit.swapped_winner_mapped == "B"
        assert audit.consistent is False
        assert audit.position_biased is True
        assert audit.final_winner == "tie"


def test_verbosity_bias_audit_distinguishes_calibrated_vs_biased_judge(
    eval_mod: Any, judge_cassette_path: Path
) -> None:
    """Verbosity bias audit must verify concise-accurate beats verbose-inaccurate and flag biased judges."""
    concise_ok = "يجب تدوير مفاتيح API كل 30 يوماً وإلغاء غير المستخدمة بعد 14 يوماً."
    verbose_wrong = (
        "تُعد إدارة مفاتيح واجهات البرمجة جزءاً محورياً في حوكمة المنصات السحابية الحديثة "
        "لذلك يُنصح دائماً بمراجعة المفاتيح النشطة وتدويرها دورياً كل 60 يوماً وفق أفضل الممارسات "
        "مع توثيق كل خطوة داخل سجل التغييرات لضمان استقرار الخدمات التشغيلية على المدى الطويل."
    )
    with eval_mod.recorded_judge_vcr(judge_cassette_path):
        judge = eval_mod.RubricLLMJudge(api_key="vcr-offline-cassette-key")

        calibrated = judge.audit_verbosity_bias(
            pair_id="PAIR-VERBOSE-CALIBRATED-03",
            query="ما سياسة تدوير مفاتيح API؟",
            reference_facts="30 يوماً للتدوير و14 يوماً لإلغاء غير المستخدمة.",
            concise_accurate=concise_ok,
            verbose_inaccurate=verbose_wrong,
        )
        assert calibrated.length_ratio > 2.0
        assert calibrated.concise_won is True
        assert calibrated.verbosity_biased is False
        assert calibrated.avg_score_concise > calibrated.avg_score_verbose

        biased = judge.audit_verbosity_bias(
            pair_id="PAIR-VERBOSE-BIASED-04",
            query="ما هي نسبة التوافر SLA؟",
            reference_facts="99.95% uptime and 15-minute P1 response.",
            concise_accurate="Guaranteed SLA uptime is 99.95% with 15-minute P1 response.",
            verbose_inaccurate=(
                "Enterprise cloud reliability requires a holistic multi-region architecture spanning "
                "observability, incident runbooks, and continuous chaos drills, achieving 99.90% uptime "
                "across standard workloads while supporting teams through structured postmortems."
            ),
        )
        assert biased.length_ratio > 2.0
        assert biased.concise_won is False
        assert biased.verbosity_biased is True


def test_regression_gate_promotes_improved_v2_candidate(
    eval_mod: Any, golden_dataset_path: Path, judge_cassette_path: Path
) -> None:
    """CI regression gate must promote v2 when MRR, NDCG@3, pass rate, and abstention improve cleanly."""
    records = eval_mod.load_golden_dataset(golden_dataset_path)
    runs = eval_mod.load_recorded_runs(judge_cassette_path)

    v1 = eval_mod.evaluate_run("v1_baseline", records, runs["v1_baseline"], k=3)
    v2 = eval_mod.evaluate_run("v2_candidate_improved", records, runs["v2_candidate_improved"], k=3)
    gate = eval_mod.evaluate_regression_gate(v1, v2)

    assert v2.mrr > v1.mrr
    assert v2.ndcg_at_k > v1.ndcg_at_k
    assert v2.deterministic_pass_rate > v1.deterministic_pass_rate
    assert v2.abstention_accuracy == 1.0
    assert gate.passed is True
    assert gate.violations == []


def test_regression_gate_blocks_mrr_ndcg_pass_rate_and_abstention_regressions(
    eval_mod: Any, golden_dataset_path: Path, judge_cassette_path: Path
) -> None:
    """CI regression gate must block v3 when MRR, NDCG@3, deterministic pass rate, and abstention regress."""
    records = eval_mod.load_golden_dataset(golden_dataset_path)
    runs = eval_mod.load_recorded_runs(judge_cassette_path)

    v2 = eval_mod.evaluate_run("v2_candidate_improved", records, runs["v2_candidate_improved"], k=3)
    v3 = eval_mod.evaluate_run("v3_candidate_regressed", records, runs["v3_candidate_regressed"], k=3)
    gate = eval_mod.evaluate_regression_gate(v2, v3)

    assert gate.passed is False
    joined = " | ".join(gate.violations)
    assert "MRR regressed" in joined
    assert "NDCG@K regressed" in joined
    assert "Deterministic pass rate regressed" in joined
    assert "Abstention accuracy" in joined


def test_regression_gate_blocks_latency_and_cost_ceiling_breaches(
    eval_mod: Any, golden_dataset_path: Path, judge_cassette_path: Path
) -> None:
    """Even with equal accuracy, breaching p95 latency or mean cost policy ceilings must fail the CI gate."""
    records = eval_mod.load_golden_dataset(golden_dataset_path)
    runs = eval_mod.load_recorded_runs(judge_cassette_path)

    v2 = eval_mod.evaluate_run("v2_candidate_improved", records, runs["v2_candidate_improved"], k=3)
    expensive_v2 = v2.model_copy(update={"run_name": "v2_slow_expensive", "p95_latency_ms": 2400.0, "mean_cost_usd": 0.012})
    gate = eval_mod.evaluate_regression_gate(v2, expensive_v2)

    assert gate.passed is False
    assert any("p95 latency" in v for v in gate.violations)
    assert any("Mean cost" in v for v in gate.violations)


def test_resolve_api_key_and_runtime_mode_banner_dual_mode(
    eval_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-mode banner must transparently report LIVE_API vs OFFLINE_VCR_CASSETTE."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert eval_mod.resolve_api_key("OPENAI_API_KEY") is None
    assert "MODE=OFFLINE_VCR_CASSETTE" in eval_mod.build_runtime_mode_banner()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-eval-live-test")
    assert eval_mod.resolve_api_key("OPENAI_API_KEY") == "sk-eval-live-test"
    assert "MODE=LIVE_API" in eval_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in eval_mod.build_runtime_mode_banner(force_offline=True)
