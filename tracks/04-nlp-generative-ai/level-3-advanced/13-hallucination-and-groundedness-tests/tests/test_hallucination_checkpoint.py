"""Proof-of-Build checkpoint tests for Track 04 / Station 13 (Hallucination & Groundedness)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def test_atomic_claim_decomposition_preserves_bilingual_numbers_and_entities(
    sdc_t04_s13_mod: Any,
) -> None:
    """Multi-clause Arabic & English answers must split into atomic claims preserving numbers."""
    ar_answer = (
        "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند تسريب البيانات، "
        "كما تبلغ ضريبة القيمة المضافة لدى ZATCA نسبة 15% على الفواتير القياسية."
    )
    claims = sdc_t04_s13_mod.decompose_into_atomic_claims(ar_answer)
    assert len(claims) >= 2
    all_nums = [n for c in claims for n in c.extracted_numbers]
    assert "72" in all_nums
    assert "15%" in all_nums

    en_answer = (
        "Organizations must notify SDAIA within 72 hours of a breach, "
        "while ZATCA Phase 2 mandates UBL 2.1 XML format."
    )
    en_claims = sdc_t04_s13_mod.decompose_into_atomic_claims(en_answer)
    assert len(en_claims) >= 2
    assert any("SDAIA" in c.extracted_entities for c in en_claims)


def test_nli_cross_encoder_trains_and_generalizes_on_bilingual_val(
    sdc_t04_s13_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Real HF BertForSequenceClassification NLI model must converge and exceed 75% val accuracy."""
    report, artifacts = sdc_t04_s13_bundle
    assert report.nli_param_count > 5_000
    assert report.train_end_loss < report.train_start_loss * 0.35
    assert report.val_accuracy >= 0.75
    assert report.val_macro_f1 >= 0.75

    nli = artifacts["nli_model"]
    probs = nli.predict_proba(
        [
            (
                "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
                "يجب إخطار سدايا خلال 72 ساعة من اكتشاف تسريب البيانات الشخصية.",
            )
        ]
    )
    assert probs.shape == (1, 3)
    assert np.isclose(np.sum(probs[0]), 1.0, atol=1e-5)


def test_grounded_answers_pass_and_hallucinated_answers_block(
    sdc_t04_s13_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Claim-level NLI policy gate must PASS grounded bilingual answers and BLOCK hallucinations."""
    report, _ = sdc_t04_s13_bundle
    by_id = {a.case_id: a for a in report.answer_audits}

    assert by_id["AR_GROUNDED"].policy_decision == "PASS"
    assert by_id["AR_GROUNDED"].contradicted_count == 0
    assert by_id["EN_GROUNDED"].policy_decision == "PASS"
    assert by_id["EN_GROUNDED"].contradicted_count == 0

    assert by_id["AR_HALLUCINATED"].policy_decision == "BLOCK_AND_ABSTAIN"
    assert by_id["AR_HALLUCINATED"].contradicted_count >= 1
    assert by_id["EN_HALLUCINATED"].policy_decision == "BLOCK_AND_ABSTAIN"
    assert by_id["EN_HALLUCINATED"].contradicted_count >= 1


def test_semantic_entropy_separates_paraphrasing_from_confabulation(
    sdc_t04_s13_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Bidirectional NLI semantic entropy must be low for paraphrases and high for confabulations."""
    report, _ = sdc_t04_s13_bundle
    by_id = {s.prompt_id: s for s in report.semantic_entropy_results}

    assert by_id["AR_Paraphrase"].num_clusters == 1
    assert by_id["AR_Paraphrase"].semantic_entropy_nats < 0.05
    assert by_id["AR_Confab"].num_clusters >= 2
    assert by_id["AR_Confab"].semantic_entropy_nats > by_id["AR_Paraphrase"].semantic_entropy_nats + 0.50

    assert by_id["EN_Paraphrase"].num_clusters == 1
    assert by_id["EN_Paraphrase"].semantic_entropy_nats < 0.05
    assert by_id["EN_Confab"].num_clusters >= 2
    assert by_id["EN_Confab"].semantic_entropy_nats > by_id["EN_Paraphrase"].semantic_entropy_nats + 0.50


def test_calibration_ece_temperature_and_aurc_invariants(
    sdc_t04_s13_mod: Any,
    sdc_t04_s13_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """Verify ECE bounds, AURC >= Oracle AURC, and diagnostic PNG export."""
    report, artifacts = sdc_t04_s13_bundle
    cal = report.calibration

    assert 0.0 <= cal.ece_uncalibrated <= 1.0
    assert 0.0 <= cal.ece_calibrated <= 1.0
    assert cal.optimal_temperature > 0.0
    assert 0.0 <= cal.oracle_aurc <= cal.aurc + 1e-6 <= 1.0
    assert 0.0 < cal.coverage_at_recommended <= 1.0
    assert 0.0 <= cal.selective_risk_at_recommended <= 1.0

    # Synthetic unit check: perfect confidence ordering matches oracle AURC
    conf = np.array([0.95, 0.90, 0.80, 0.30])
    corr = np.array([1.0, 1.0, 1.0, 0.0])
    aurc, oracle, _, _, _ = sdc_t04_s13_mod.compute_risk_coverage_aurc(conf, corr)
    assert np.isclose(aurc, oracle, atol=1e-6)

    out_png = tmp_path / "station13_diag.png"
    sdc_t04_s13_mod.plot_hallucination_diagnostics(artifacts, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 8_000
