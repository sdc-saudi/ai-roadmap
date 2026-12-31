#!/usr/bin/env python3
"""Capstone Evaluation Engine & CLI: Macro/Micro-F1, CheckList Probes, Subgroup Slices & Pydantic Report."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import accuracy_score, f1_score

# Support running directly as `python3 starter/nlp_triage_pkg/evaluate.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nlp_triage_pkg.dataset_and_norm import (
        SUBGROUPS,
        LeakageAuditResult,
        TriageSample,
        make_deduplicated_triage_splits,
    )
    from nlp_triage_pkg.models import (
        BertTriageTrainerResult,
        FittedBertModel,
        FittedSparseModel,
        SparseTriageResult,
        train_and_eval_offline_bert,
        train_and_eval_sparse_baseline,
    )
else:
    from .dataset_and_norm import (
        SUBGROUPS,
        LeakageAuditResult,
        TriageSample,
        make_deduplicated_triage_splits,
    )
    from .models import (
        BertTriageTrainerResult,
        FittedBertModel,
        FittedSparseModel,
        SparseTriageResult,
        train_and_eval_offline_bert,
        train_and_eval_sparse_baseline,
    )

torch.set_num_threads(1)


class TriageBenchmarkConfig(BaseModel):
    """Deterministic configuration for Track 04 Level 1 Capstone evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    leakage_threshold: float = Field(default=85.0, ge=50.0, le=100.0)
    bpe_vocab_size: int = Field(default=384, ge=128, le=1024)
    bert_max_len: int = Field(default=28, ge=24, le=128)
    bert_epochs: int = Field(default=22, ge=6, le=50)
    bert_batch_size: int = Field(default=16, ge=8, le=128)
    bert_lr: float = Field(default=8e-4, gt=0.0, lt=0.1)


class SubgroupSliceMetric(BaseModel):
    """Per-subgroup slice performance (MSA vs Saudi/Gulf, Egyptian, AR-EN Code-Switch, English)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subgroup: str
    sample_count: int = Field(ge=1)
    sparse_accuracy: float = Field(ge=0.0, le=1.0)
    sparse_macro_f1: float = Field(ge=0.0, le=1.0)
    bert_accuracy: float = Field(ge=0.0, le=1.0)
    bert_macro_f1: float = Field(ge=0.0, le=1.0)


class CheckListProbeResult(BaseModel):
    """Behavioral CheckList probe pass rates (Arabic/English negation & code-switching invariance)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probe_name: str
    probe_type: str
    case_count: int = Field(ge=1)
    sparse_pass_rate: float = Field(ge=0.0, le=1.0)
    bert_pass_rate: float = Field(ge=0.0, le=1.0)


class NLPTriageReport(BaseModel):
    """Complete Pydantic v2 capstone report combining leakage audit, model benchmarks, slices & CheckList."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corpus_size: int = Field(ge=300)
    train_size: int = Field(ge=1)
    val_size: int = Field(ge=1)
    locked_test_size: int = Field(ge=1)
    val_leakage: LeakageAuditResult
    test_leakage: LeakageAuditResult
    sparse_baseline: SparseTriageResult
    offline_bert: BertTriageTrainerResult
    subgroup_slices: list[SubgroupSliceMetric]
    checklist_probes: list[CheckListProbeResult]
    recommended_production_model: str


def _evaluate_subgroup_slices(
    test_samples: list[TriageSample],
    sparse_model: FittedSparseModel,
    bert_model: FittedBertModel,
) -> list[SubgroupSliceMetric]:
    slices: list[SubgroupSliceMetric] = []
    for sg in SUBGROUPS:
        sg_samples = [s for s in test_samples if s.subgroup == sg]
        if not sg_samples:
            continue
        xs = [s.text for s in sg_samples]
        ys = [s.label for s in sg_samples]
        sp_preds = sparse_model.predict_labels(xs)
        bt_preds = bert_model.predict_labels(xs)
        slices.append(
            SubgroupSliceMetric(
                subgroup=sg,
                sample_count=len(sg_samples),
                sparse_accuracy=round(float(accuracy_score(ys, sp_preds)), 4),
                sparse_macro_f1=round(float(f1_score(ys, sp_preds, average="macro", zero_division=0)), 4),
                bert_accuracy=round(float(accuracy_score(ys, bt_preds)), 4),
                bert_macro_f1=round(float(f1_score(ys, bt_preds, average="macro", zero_division=0)), 4),
            )
        )
    return slices


def _run_checklist_probes(
    sparse_model: FittedSparseModel,
    bert_model: FittedBertModel,
) -> list[CheckListProbeResult]:
    # 1. Negation / Distractor Behavioral Probes (e.g. "not a billing issue, app crashes 502")
    negation_cases: list[tuple[str, str]] = [
        ("ما عندي مشكلة في الدخول لكن تم خصم رسوم الاشتراك مرتين من بطاقة مدى", "billing_payments"),
        ("التطبيق ما يشتغل أبداً وزر الحفظ معلق ويطلع خطأ 502 بعد التحديث", "technical_bug"),
        ("ما قدرت أسجل دخول لحسابي لأن رمز التحقق المؤقت لا يصل لجوالي", "account_access"),
        ("دخل شخص غريب حسابي بدون إذني وحوّل رصيد وأشتبه في اختراق واحتيال", "security_fraud"),
        ("not a password issue the mobile app crashes with 504 gateway timeout bug", "technical_bug"),
        ("not a technical bug my credit card was charged twice for monthly invoice", "billing_payments"),
    ]

    # 2. Code-Switching Invariance Pairs (MSA/Gulf <-> AR-EN code-switching must preserve predicted intent)
    code_switch_pairs: list[tuple[str, str, str]] = [
        (
            "تم خصم مبلغ الاشتراك مرتين من البطاقة وأطلب استرداد الفاتورة",
            "حصل double charge على الـ subscription وأطلب refund للفاتورة",
            "billing_payments",
        ),
        (
            "يتوقف التطبيق فجأة مع خطأ 502 عند تحميل لوحة التقارير",
            "الـ mobile app يعمل crash مع 502 error في الـ dashboard",
            "technical_bug",
        ),
        (
            "لا أستطيع تسجيل الدخول لأن رمز التحقق الثنائي لا يصل للهاتف",
            "ما أقدر أسوي login لأن الـ otp code للـ 2fa ما يوصل",
            "account_access",
        ),
        (
            "تنبيه دخول مشبوه من دولة أخرى ورسالة تصيد احتيالي لسرقة كلمة السر",
            "وصلني unauthorized login alert و phishing email احتيالي للـ password",
            "security_fraud",
        ),
    ]

    neg_xs = [t for t, _ in negation_cases]
    neg_ys = [y for _, y in negation_cases]
    neg_sp = round(float(accuracy_score(neg_ys, sparse_model.predict_labels(neg_xs))), 4)
    neg_bt = round(float(accuracy_score(neg_ys, bert_model.predict_labels(neg_xs))), 4)

    # Invariance pass: both variants predicted correctly AND match each other
    cs_a = [a for a, _, _ in code_switch_pairs]
    cs_b = [b for _, b, _ in code_switch_pairs]
    cs_y = [y for _, _, y in code_switch_pairs]
    sp_a, sp_b = sparse_model.predict_labels(cs_a), sparse_model.predict_labels(cs_b)
    bt_a, bt_b = bert_model.predict_labels(cs_a), bert_model.predict_labels(cs_b)

    cs_sp = round(sum(1 for a, b, y in zip(sp_a, sp_b, cs_y, strict=True) if a == b == y) / len(cs_y), 4)
    cs_bt = round(sum(1 for a, b, y in zip(bt_a, bt_b, cs_y, strict=True) if a == b == y) / len(cs_y), 4)

    return [
        CheckListProbeResult(
            probe_name="Negation_and_Distractor_DIR",
            probe_type="DIR",
            case_count=len(negation_cases),
            sparse_pass_rate=neg_sp,
            bert_pass_rate=neg_bt,
        ),
        CheckListProbeResult(
            probe_name="Arabic_English_CodeSwitch_INV",
            probe_type="INV",
            case_count=len(code_switch_pairs),
            sparse_pass_rate=cs_sp,
            bert_pass_rate=cs_bt,
        ),
    ]


def run_triage_evaluation(
    *,
    config: TriageBenchmarkConfig | None = None,
    checkpoint_dir: Path | None = None,
) -> NLPTriageReport:
    """Execute complete Track 04 L1 Capstone pipeline: dedup audit, sparse vs offline BERT, CheckList & slices."""
    cfg = config or TriageBenchmarkConfig()
    bundle = make_deduplicated_triage_splits(seed=cfg.seed, leakage_threshold=cfg.leakage_threshold)

    sparse_fitted = train_and_eval_sparse_baseline(
        bundle.train, bundle.val, bundle.locked_test, seed=cfg.seed
    )

    if checkpoint_dir is None:
        with tempfile.TemporaryDirectory(prefix="sdc_t04_p1_") as tmp:
            bert_fitted = train_and_eval_offline_bert(
                bundle.train,
                bundle.val,
                bundle.locked_test,
                checkpoint_dir=Path(tmp),
                vocab_size=cfg.bpe_vocab_size,
                max_len=cfg.bert_max_len,
                epochs=cfg.bert_epochs,
                batch_size=cfg.bert_batch_size,
                lr=cfg.bert_lr,
                seed=cfg.seed,
            )
    else:
        bert_fitted = train_and_eval_offline_bert(
            bundle.train,
            bundle.val,
            bundle.locked_test,
            checkpoint_dir=checkpoint_dir,
            vocab_size=cfg.bpe_vocab_size,
            max_len=cfg.bert_max_len,
            epochs=cfg.bert_epochs,
            batch_size=cfg.bert_batch_size,
            lr=cfg.bert_lr,
            seed=cfg.seed,
        )

    slices = _evaluate_subgroup_slices(bundle.locked_test, sparse_fitted, bert_fitted)
    probes = _run_checklist_probes(sparse_fitted, bert_fitted)

    winner = (
        "Char+Word_TFIDF_LogReg"
        if sparse_fitted.result.val_macro_f1 >= bert_fitted.result.best_val_macro_f1
        else "Offline_BertForSequenceClassification"
    )

    return NLPTriageReport(
        corpus_size=len(bundle.train) + len(bundle.val) + len(bundle.locked_test),
        train_size=len(bundle.train),
        val_size=len(bundle.val),
        locked_test_size=len(bundle.locked_test),
        val_leakage=bundle.val_leakage,
        test_leakage=bundle.test_leakage,
        sparse_baseline=sparse_fitted.result,
        offline_bert=bert_fitted.result,
        subgroup_slices=slices,
        checklist_probes=probes,
        recommended_production_model=winner,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 04 Level 1 Capstone: Bilingual NLP Triage Evaluator")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional SafeTensors output dir")
    args = parser.parse_args()

    report = run_triage_evaluation(checkpoint_dir=args.checkpoint_dir)
    print(f"=== Track 04 L1 Capstone: Bilingual NLP Triage ({report.corpus_size} samples) ===")
    print(
        f"  Leakage Audit (rapidfuzz < {report.test_leakage.threshold:.0f}): "
        f"Val max_sim={report.val_leakage.max_observed_similarity:.1f} (leaked={report.val_leakage.leaked_count}) | "
        f"Test max_sim={report.test_leakage.max_observed_similarity:.1f} (leaked={report.test_leakage.leaked_count})"
    )
    sp = report.sparse_baseline
    bt = report.offline_bert
    print(
        f"  Sparse Char(3-5)+Word TF-IDF + LogReg : Val Macro-F1={sp.val_macro_f1:.4f} | "
        f"Locked Test Macro-F1={sp.locked_test_macro_f1:.4f} | Micro-F1={sp.locked_test_micro_f1:.4f}"
    )
    print(
        f"  Offline BertForSequenceClassification : Val Macro-F1={bt.best_val_macro_f1:.4f} | "
        f"Locked Test Macro-F1={bt.locked_test_macro_f1:.4f} | SafeTensors exact={bt.checkpoint.logit_reload_exact} "
        f"(sha256={bt.checkpoint.sha256[:12]}...)"
    )
    print("\n=== Subgroup Slice Report (MSA vs Dialects & Code-Switching) ===")
    for sl in report.subgroup_slices:
        print(
            f"  {sl.subgroup:<12} (n={sl.sample_count:2d}) | Sparse Acc={sl.sparse_accuracy:.2f} | "
            f"BERT Acc={sl.bert_accuracy:.2f}"
        )
    print("\n=== CheckList Behavioral Probes ===")
    for pr in report.checklist_probes:
        print(
            f"  {pr.probe_name:<30} ({pr.probe_type}) | Sparse={pr.sparse_pass_rate:.2f} | BERT={pr.bert_pass_rate:.2f}"
        )
    print(f"\nRecommended by Val Macro-F1: {report.recommended_production_model}")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote NLPTriageReport JSON to {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
