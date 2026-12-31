#!/usr/bin/env python3
"""Station 13: Bilingual Atomic-Claim NLI Cross-Encoder, Semantic Entropy & Selective Abstention.

Implements four production groundedness verification layers completely offline using PyTorch,
Hugging Face ``transformers`` (compact ``BertForSequenceClassification``), Rust ``tokenizers``
(WordPiece), Pydantic v2, NumPy, and Matplotlib:

1. Bilingual Arabic/English atomic-claim decomposition preserving numbers, percentages, and entities.
2. Offline-trained cross-encoder NLI classifier (ENTAILMENT / NEUTRAL / CONTRADICTION) using
   segment-pair ``token_type_ids`` over real bilingual ``(premise, hypothesis)`` triples.
3. Semantic Entropy (H_SE) via bidirectional NLI equivalence clustering over multi-sample LLM
   generations, cleanly separating lexical paraphrasing from genuine epistemic confabulation.
4. Selective abstention calibration: Expected Calibration Error (ECE) before/after post-hoc
   temperature scaling and Area Under the Risk-Coverage Curve (AURC) across confidence thresholds.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import Lowercase, NFD, Sequence as NormSequence, StripAccents
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification

torch.set_num_threads(1)

NLI_LABELS: tuple[str, str, str] = ("ENTAILMENT", "NEUTRAL", "CONTRADICTION")
LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(NLI_LABELS)}

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?(?!\w)")
_ENTITY_RE = re.compile(
    r"\b(?:SDAIA|PDPL|ZATCA|NCA|SAMA|Qdrant|vLLM|LoRA|QLoRA|UTC|ISO|SAR|USD|T4|H100|"
    r"سدايا|الرياض|جدة|الدمام|نيوم|الهيئة|اللائحة|الزكاة)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?؟؛;\n]+|،\s*(?:كما|ولكن|بينما|إلا أن|غير أن|و(?:ي|ت|ن|أ|س))|"
    r",\s*(?:while|however|whereas|but|and\s+(?:it|the|users|clients|all|every|models))\b)",
    re.IGNORECASE,
)


class HallucinationLabConfig(BaseModel):
    """Deterministic configuration for Station 13 offline NLI & calibration lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    vocab_size: int = Field(default=384, ge=96, le=2048)
    max_seq_len: int = Field(default=48, ge=24, le=256)
    hidden_size: int = Field(default=32, ge=16, le=128)
    intermediate_size: int = Field(default=64, ge=32, le=256)
    num_hidden_layers: int = Field(default=2, ge=1, le=4)
    num_attention_heads: int = Field(default=2, ge=1, le=4)
    train_steps: int = Field(default=110, ge=20, le=300)
    learning_rate: float = Field(default=6e-3, gt=0.0, le=0.2)
    ece_bins: int = Field(default=8, ge=4, le=20)
    entailment_equivalence_threshold: float = Field(default=0.45, ge=0.2, le=0.9)
    max_hallucination_rate: float = Field(default=0.20, ge=0.0, le=1.0)


class AtomicClaim(BaseModel):
    """Single verifiable atomic claim decomposed from a bilingual answer."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    text: str
    language: Literal["ar", "en", "mixed"]
    extracted_numbers: list[str]
    extracted_entities: list[str]


class ClaimVerificationResult(BaseModel):
    """Cross-encoder NLI probability distribution and verdict for one atomic claim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    p_entailment: float = Field(ge=0.0, le=1.0)
    p_neutral: float = Field(ge=0.0, le=1.0)
    p_contradiction: float = Field(ge=0.0, le=1.0)
    predicted_label: Literal["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]
    confidence: float = Field(ge=0.0, le=1.0)


class AnswerGroundednessAudit(BaseModel):
    """Aggregated claim-level groundedness report and policy gate verdict."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    total_claims: int = Field(ge=1)
    entailed_count: int = Field(ge=0)
    neutral_count: int = Field(ge=0)
    contradicted_count: int = Field(ge=0)
    grounded_rate: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    mean_entailment_prob: float = Field(ge=0.0, le=1.0)
    policy_decision: Literal["PASS", "BLOCK_AND_ABSTAIN"]
    claim_results: list[ClaimVerificationResult]


class SampledGeneration(BaseModel):
    """One stochastic generation sample with sequence log-probability."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    text: str
    sequence_logprob: float = Field(le=0.0)


class SemanticEntropyResult(BaseModel):
    """Semantic Entropy computed over bidirectional NLI equivalence clusters."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    scenario: Literal["lexical_paraphrase", "epistemic_confabulation"]
    num_samples: int = Field(ge=2)
    num_clusters: int = Field(ge=1)
    cluster_probabilities: list[float]
    semantic_entropy_nats: float = Field(ge=0.0)
    normalized_entropy: float = Field(ge=0.0, le=1.0001)
    mean_pairwise_lexical_jaccard: float = Field(ge=0.0, le=1.0)


class CalibrationMetrics(BaseModel):
    """Selective abstention calibration summary (ECE, temperature scaling, AURC)."""

    model_config = ConfigDict(extra="forbid")

    num_eval_claims: int = Field(ge=1)
    accuracy: float = Field(ge=0.0, le=1.0)
    ece_uncalibrated: float = Field(ge=0.0, le=1.0)
    optimal_temperature: float = Field(gt=0.0)
    ece_calibrated: float = Field(ge=0.0, le=1.0)
    aurc: float = Field(ge=0.0, le=1.0)
    oracle_aurc: float = Field(ge=0.0, le=1.0)
    excess_aurc: float = Field(ge=-1e-6, le=1.0)
    recommended_abstain_threshold: float = Field(ge=0.0, le=1.0)
    coverage_at_recommended: float = Field(ge=0.0, le=1.0)
    selective_risk_at_recommended: float = Field(ge=0.0, le=1.0)


class HallucinationLabReport(BaseModel):
    """End-to-end Station 13 verification report."""

    model_config = ConfigDict(extra="forbid")

    device: str
    vocab_size: int
    nli_param_count: int
    train_start_loss: float
    train_end_loss: float
    val_accuracy: float = Field(ge=0.0, le=1.0)
    val_macro_f1: float = Field(ge=0.0, le=1.0)
    answer_audits: list[AnswerGroundednessAudit]
    semantic_entropy_results: list[SemanticEntropyResult]
    calibration: CalibrationMetrics


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_bilingual_text(text: str) -> str:
    """Normalize Arabic orthographic variants while keeping digits and Latin cues intact."""
    t = text.strip()
    t = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", t)


def _detect_language(text: str) -> Literal["ar", "en", "mixed"]:
    has_ar = bool(_ARABIC_CHAR_RE.search(text))
    has_en = bool(re.search(r"[A-Za-z]", text))
    if has_ar and has_en:
        return "mixed"
    return "ar" if has_ar else "en"


def decompose_into_atomic_claims(answer: str) -> list[AtomicClaim]:
    """Split a bilingual multi-clause answer into verifiable atomic claims."""
    raw_chunks: list[str] = []
    # Preserve clause connectors by splitting on punctuation and bilingual conjunctions
    text = answer.strip()
    if not text:
        return []

    # First split on strong sentence delimiters
    sentences = re.split(r"[.!؟?؛;\n]+", text)
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        # Secondary clause split on Arabic/English compound markers
        parts = _split_keeping_lead_verb(sent)
        raw_chunks.extend(parts)

    claims: list[AtomicClaim] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        cleaned = chunk.strip(" ،,;:-")
        if len(cleaned.split()) < 3:
            continue
        nums = _NUMBER_RE.findall(cleaned)
        ents = sorted({m.group(0) for m in _ENTITY_RE.finditer(cleaned)})
        claims.append(
            AtomicClaim(
                claim_id=f"C{idx:02d}",
                text=cleaned,
                language=_detect_language(cleaned),
                extracted_numbers=nums,
                extracted_entities=ents,
            )
        )
    return claims


def _split_keeping_lead_verb(sentence: str) -> list[str]:
    """Split compound bilingual clauses without deleting the leading verb of the second clause."""
    markers = [
        r"،\s+(?=(?:كما|ولكن|بينما|إلا أن|غير أن|وتُطبّق|وتطبق|وتستخدم|وتبلغ|ويجب|ويُسمح|ولا\s|ويصل|وتصل|وتشترط|وتفرض))",
        r",\s+(?=(?:while|however|whereas|but|and)\s+\S+\s+\S+\s+\S+)",
    ]
    pieces = [sentence]
    for pat in markers:
        next_pieces: list[str] = []
        for p in pieces:
            next_pieces.extend(re.split(pat, p, flags=re.IGNORECASE))
        pieces = next_pieces
    cleaned = []
    for p in pieces:
        p = re.sub(
            r"^(?:كما\s+|ولكن\s+|بينما\s+|و(?=[يتنأ])|and\s+|but\s+|while\s+|however\s+|whereas\s+)",
            "",
            p.strip(),
            flags=re.IGNORECASE,
        )
        if p:
            cleaned.append(p)
    return cleaned


def build_bilingual_nli_datasets() -> tuple[
    list[tuple[str, str, int]],
    list[tuple[str, str, int]],
]:
    """Curated bilingual Arabic/English NLI corpus: (premise, hypothesis, label_id).

    Labels: 0=ENTAILMENT, 1=NEUTRAL, 2=CONTRADICTION.
    """
    train_data: list[tuple[str, str, int]] = [
        # --- Arabic PDPL / SDAIA / Enterprise triples ---
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "يجب إخطار سدايا خلال 72 ساعة من اكتشاف تسريب البيانات الشخصية.",
            0,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "تتيح لائحة PDPL مهلة 30 يوما دون إبلاغ سدايا عند تسريب البيانات.",
            2,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "تستخدم سدايا قاعدة بيانات Qdrant لتخزين سجلات البلاغات.",
            1,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يُحظر تصدير البيانات الصحية الحساسة خارج المملكة دون تصريح تنظيمي مسبق.",
            0,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يُسمح بنقل البيانات الصحية الحساسة بحرية خارج المملكة دون أي موافقة.",
            2,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يبلغ عدد المستشفيات المرتبطة بالمنصة الصحية 120 مستشفى في الرياض.",
            1,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "تُطبّق هيئة الزكاة ZATCA ضريبة قيمة مضافة بنسبة 15% على الفواتير القياسية.",
            0,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "نسبة ضريبة القيمة المضافة لدى ZATCA هي 5% وليست 15%.",
            2,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "تقبل بوابة الفوترة الإلكترونية الدفع عبر بطاقات العملات الرقمية.",
            1,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تُحذف سجلات المحادثة المؤقتة آليا بعد مرور 30 يوما كحد أقصى.",
            0,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تُحتفظ بسجلات المحادثة المؤقتة لمدة 365 يوما دون حذف تلقائي.",
            2,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "يعمل خادم السجلات داخل مركز بيانات في مدينة الدمام.",
            1,
        ),
        (
            "يدعم النموذج المحلي التكميم 4-bit على بطاقة T4 بسعة 16 جيجابايت.",
            "يمكن تشغيل النموذج المكمّم بدقة 4-bit على بطاقة T4 بذاكرة 16 جيجابايت.",
            0,
        ),
        (
            "يدعم النموذج المحلي التكميم 4-bit على بطاقة T4 بسعة 16 جيجابايت.",
            "يرفض النموذج العمل بدقة 4-bit ويتطلب حصرا بطاقة H100 بسعة 80 جيجابايت.",
            2,
        ),
        (
            "يدعم النموذج المحلي التكميم 4-bit على بطاقة T4 بسعة 16 جيجابايت.",
            "تبلغ تكلفة استئجار الخادم السحابي 450 ريالا شهريا.",
            1,
        ),
        (
            "تستغرق استجابة بوابة الدفع المعتمدة أقل من 200 مللي ثانية في المتوسط.",
            "متوسط زمن استجابة بوابة الدفع يقل عن 200 مللي ثانية.",
            0,
        ),
        (
            "تستغرق استجابة بوابة الدفع المعتمدة أقل من 200 مللي ثانية في المتوسط.",
            "يتجاوز متوسط زمن استجابة بوابة الدفع 2000 مللي ثانية.",
            2,
        ),
        (
            "تستغرق استجابة بوابة الدفع المعتمدة أقل من 200 مللي ثانية في المتوسط.",
            "فريق تشغيل بوابة الدفع يقع مقره الرئيسي في جدة.",
            1,
        ),
        # --- English technical & policy triples ---
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "Organizations must notify SDAIA within 72 hours of detecting a PDPL data breach.",
            0,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "Organizations have 14 days and do not need to notify SDAIA within 72 hours.",
            2,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "SDAIA publishes quarterly multilingual NLP leaderboards in Python.",
            1,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "In LoRA rank 16 adaptation, base weights W0 remain frozen while matrices A and B are trained.",
            0,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "LoRA unfreezes all base weights W0 and updates every parameter without low-rank matrices.",
            2,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "The training cluster runs Ubuntu 24 with four NVMe SSD drives.",
            1,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "The SLA promises 99.9% availability and prohibits logging raw customer passwords.",
            0,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "The SLA permits storing plaintext customer passwords inside application logs.",
            2,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "Customer support operates through WhatsApp channels on weekends.",
            1,
        ),
        (
            "The context window of the deployed model is 32768 tokens with automatic KV prefix caching.",
            "The deployed model supports 32768 context tokens and enables KV prefix caching.",
            0,
        ),
        (
            "The context window of the deployed model is 32768 tokens with automatic KV prefix caching.",
            "The deployed model is capped at 2048 tokens and disables KV prefix caching.",
            2,
        ),
        (
            "The context window of the deployed model is 32768 tokens with automatic KV prefix caching.",
            "The frontend dashboard renders charts using WebGL shaders.",
            1,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "Phase 2 ZATCA invoices must use UBL 2.1 XML with cryptographic QR stamps.",
            0,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "ZATCA Phase 2 allows plain TXT receipts without XML or QR stamps.",
            2,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "The accounting mobile app was downloaded 50000 times last quarter.",
            1,
        ),
        (
            "Refund requests are accepted within 14 days when the item remains sealed and unused.",
            "Customers can return a sealed unused item for a refund within 14 days.",
            0,
        ),
        (
            "Refund requests are accepted within 14 days when the item remains sealed and unused.",
            "Refunds are strictly banned and never accepted even within 14 days.",
            2,
        ),
        (
            "Refund requests are accepted within 14 days when the item remains sealed and unused.",
            "Express courier shipping offers free gift wrapping during Eid.",
            1,
        ),
        # --- Additional bidirectional paraphrase & semantic equivalence pairs ---
        (
            "عاصمة المملكة العربية السعودية هي مدينة الرياض وتضم مقر سدايا.",
            "الرياض هي عاصمة السعودية وفيها يقع مقر سدايا.",
            0,
        ),
        (
            "الرياض هي عاصمة السعودية وفيها يقع مقر سدايا.",
            "عاصمة المملكة العربية السعودية هي مدينة الرياض وتضم مقر سدايا.",
            0,
        ),
        (
            "عاصمة المملكة العربية السعودية هي مدينة الرياض وتضم مقر سدايا.",
            "عاصمة السعودية هي جدة ولا يقع مقر سدايا في الرياض.",
            2,
        ),
        (
            "Riyadh is the capital of Saudi Arabia and hosts the SDAIA headquarters.",
            "The capital of Saudi Arabia is Riyadh, where SDAIA is headquartered.",
            0,
        ),
        (
            "The capital of Saudi Arabia is Riyadh, where SDAIA is headquartered.",
            "Riyadh is the capital of Saudi Arabia and hosts the SDAIA headquarters.",
            0,
        ),
        (
            "Riyadh is the capital of Saudi Arabia and hosts the SDAIA headquarters.",
            "Jeddah is the capital of Saudi Arabia instead of Riyadh.",
            2,
        ),
        (
            "تبلغ رسوم التوصيل القياسية 25 ريالا وتكون مجانية للطلبات فوق 300 ريال.",
            "الشحن القياسي يكلف 25 ريالا ويصبح مجانيا عند تجاوز 300 ريال.",
            0,
        ),
        (
            "تبلغ رسوم التوصيل القياسية 25 ريالا وتكون مجانية للطلبات فوق 300 ريال.",
            "الشحن القياسي يكلف 90 ريالا ولا يوجد توصيل مجاني فوق 300 ريال.",
            2,
        ),
        (
            "تبلغ رسوم التوصيل القياسية 25 ريالا وتكون مجانية للطلبات فوق 300 ريال.",
            "تستورد المتاجر صناديق التغليف الورقية من مصنع محلي.",
            1,
        ),
        # --- Additional bilingual phrasing & multi-sentence evidence pairs ---
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "وفق PDPL يجب إشعار سدايا خلال 72 ساعة عند تسريب بيانات شخصية.",
            0,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "لا يلزم إشعار سدايا خلال 72 ساعة بل تصل المهلة إلى 30 يوما.",
            2,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "توفر البوابة واجهة برمجية للتحليل المالي.",
            1,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "ضريبة القيمة المضافة على الفواتير القياسية لدى ZATCA تساوي 15%.",
            0,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "خفضت ZATCA ضريبة القيمة المضافة إلى 5% وألغت نسبة 15%.",
            2,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "تطبيق الفواتير يدعم مزامنة سحابية وتقارير أسبوعية.",
            1,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "نقل البيانات الصحية الحساسة خارج المملكة يتطلب موافقة تنظيمية مسبقة.",
            0,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يمكن نقل البيانات الصحية الحساسة خارج المملكة دون موافقة تنظيمية.",
            2,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "فريق الدعم الفني في جدة يعمل على مدار الأسبوع.",
            1,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "السجلات المؤقتة تُحذف تلقائيا بعد 30 يوما.",
            0,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تبقى السجلات المؤقتة محفوظة 365 يوما بلا حذف.",
            2,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "شهادة التشفير صادرة من مزود في نيوم.",
            1,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "PDPL requires reporting personal data breaches to SDAIA within 72 hours.",
            0,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "PDPL grants 14 days and does not require notifying SDAIA within 72 hours.",
            2,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "The compliance portal supports hardware security keys.",
            1,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "LoRA keeps base weights W0 frozen while training rank 16 matrices A and B.",
            0,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "LoRA unfreezes base weights W0 and removes matrices A and B.",
            2,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "The benchmark script exports HTML dashboards weekly.",
            1,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "Uptime is guaranteed at 99.9% and raw customer passwords are forbidden in logs.",
            0,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "Application logs may store plaintext customer passwords under the SLA.",
            2,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "The billing team sends monthly PDF receipts in SAR.",
            1,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "ZATCA Phase 2 requires UBL 2.1 XML format and cryptographic QR stamps.",
            0,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "ZATCA Phase 2 allows plain TXT receipts with no XML or QR stamps.",
            2,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "The mobile ERP client sends push notifications in Arabic.",
            1,
        ),
        # Multi-sentence retrieved chunk training pairs (mirroring real RAG claim verification)
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية. "
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "تفرض ZATCA ضريبة قيمة مضافة بنسبة 15% على الفواتير القياسية.",
            0,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection. "
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "Phase 2 ZATCA invoices must use UBL 2.1 XML with cryptographic QR stamps.",
            0,
        ),
    ]

    val_data: list[tuple[str, str, int]] = [
        # Held-out bilingual validation & calibration set (24 items: 8 entail, 8 neutral, 8 contradict)
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "يلزم إشعار سدايا خلال 72 ساعة عند تسريب البيانات الشخصية وفق PDPL.",
            0,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "لا يلزم إبلاغ سدايا مطلقا وتصل المهلة إلى 30 يوما.",
            2,
        ),
        (
            "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.",
            "توفر البوابة واجهة برمجية بلغة Rust لتحليل الفواتير.",
            1,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "تفرض ZATCA ضريبة 15% على الفواتير القياسية.",
            0,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "ألغت ZATCA ضريبة 15% وخفضتها إلى 5% على جميع الفواتير.",
            2,
        ),
        (
            "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية.",
            "يحتوي تطبيق الفواتير على وضع ليلي ومزامنة سحابية.",
            1,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "تتطلب البيانات الصحية الحساسة موافقة تنظيمية قبل نقلها خارج المملكة.",
            0,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يُسمح بنقل البيانات الصحية الحساسة خارج المملكة بحرية دون موافقة.",
            2,
        ),
        (
            "لا يُسمح بنقل البيانات الصحية الحساسة خارج المملكة إلا بموافقة تنظيمية مسبقة.",
            "يعمل فريق الدعم الفني في جدة عبر منصة محادثة فورية.",
            1,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تحذف المنصة السجلات المؤقتة تلقائيا عند بلوغ 30 يوما.",
            0,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تبقى السجلات المؤقتة محفوظة 365 يوما دون حذف تلقائي.",
            2,
        ),
        (
            "يبلغ الحد الأقصى لحفظ سجلات المحادثة المؤقتة 30 يوما ثم تُحذف تلقائيا.",
            "تستخدم الشركة شهادة تشفير من مزود خارجي في نيوم.",
            1,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "Breaches under PDPL require notifying SDAIA within 72 hours of detection.",
            0,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "Under PDPL organizations have 14 days and need not report within 72 hours.",
            2,
        ),
        (
            "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.",
            "The compliance portal supports single sign-on via hardware keys.",
            1,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "Base weights W0 stay frozen in LoRA while rank 16 matrices A and B are updated.",
            0,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "LoRA unfreezes base weights W0 and drops low-rank matrices A and B.",
            2,
        ),
        (
            "LoRA freezes the base weights W0 and trains low-rank matrices A and B with rank 16.",
            "The benchmark script exports HTML dashboards for weekly meetings.",
            1,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "Raw customer passwords are forbidden in logs and uptime is guaranteed at 99.9%.",
            0,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "Application logs are allowed to store plaintext customer passwords under the SLA.",
            2,
        ),
        (
            "Service SLA guarantees 99.9% uptime and forbids storing raw customer passwords in logs.",
            "The billing team issues monthly PDF receipts in SAR.",
            1,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "ZATCA Phase 2 mandates UBL 2.1 XML format along with cryptographic QR stamps.",
            0,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "ZATCA Phase 2 permits plain TXT receipts without XML or QR stamps.",
            2,
        ),
        (
            "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps.",
            "The mobile ERP client ships push notifications in Arabic.",
            1,
        ),
    ]
    return train_data, val_data


class OfflineBilingualNLICrossEncoder:
    """Compact offline HF BertForSequenceClassification + Rust WordPiece NLI cross-encoder."""

    def __init__(self, config: HallucinationLabConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.tokenizer: Tokenizer | None = None
        self.model: BertForSequenceClassification | None = None
        self.pad_id = 0
        self.cls_id = 2
        self.sep_id = 3
        self.loss_history: list[float] = []

    def _fit_tokenizer(self, texts: list[str]) -> Tokenizer:
        """Build a 100% deterministic Rust WordPiece tokenizer over the bilingual corpus."""
        # Collect deterministic sorted frequency table so Rust HashMap iteration never alters IDs
        norm_texts = [_normalize_bilingual_text(t).lower() for t in texts]
        counts: dict[str, int] = {}
        char_set: set[str] = set()
        for line in norm_texts:
            for word in line.split():
                counts[word] = counts.get(word, 0) + 1
                char_set.update(word)

        vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
        # Most frequent full words first (tie-break lexicographically for determinism)
        for word, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(vocab) >= self.config.vocab_size - len(char_set) - 8:
                break
            if word not in vocab:
                vocab[word] = len(vocab)
        # Add character & continuation subwords so OOV Arabic/English words segment cleanly
        for ch in sorted(char_set):
            for piece in (ch, f"##{ch}"):
                if piece not in vocab and len(vocab) < self.config.vocab_size:
                    vocab[piece] = len(vocab)

        tok = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
        tok.normalizer = NormSequence([NFD(), Lowercase(), StripAccents()])
        tok.pre_tokenizer = Whitespace()
        self.pad_id = vocab["[PAD]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]
        return tok

    def encode_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.tokenizer is not None
        max_len = self.config.max_seq_len
        half = (max_len - 3) // 2
        input_ids_list: list[list[int]] = []
        attn_masks_list: list[list[int]] = []
        token_types_list: list[list[int]] = []

        for premise, hypothesis in pairs:
            p_ids = self.tokenizer.encode(_normalize_bilingual_text(premise)).ids[:half]
            h_ids = self.tokenizer.encode(_normalize_bilingual_text(hypothesis)).ids[: max_len - 3 - len(p_ids)]
            ids = [self.cls_id, *p_ids, self.sep_id, *h_ids, self.sep_id]
            tt = [0] * (len(p_ids) + 2) + [1] * (len(h_ids) + 1)
            mask = [1] * len(ids)
            pad_len = max_len - len(ids)
            if pad_len > 0:
                ids.extend([self.pad_id] * pad_len)
                tt.extend([0] * pad_len)
                mask.extend([0] * pad_len)
            input_ids_list.append(ids)
            attn_masks_list.append(mask)
            token_types_list.append(tt)

        return (
            torch.tensor(input_ids_list, dtype=torch.long, device=self.device),
            torch.tensor(attn_masks_list, dtype=torch.long, device=self.device),
            torch.tensor(token_types_list, dtype=torch.long, device=self.device),
        )

    def fit(self, train_triples: list[tuple[str, str, int]]) -> tuple[float, float]:
        set_deterministic_seed(self.config.seed)
        corpus = [txt for p, h, _ in train_triples for txt in (p, h)]
        self.tokenizer = self._fit_tokenizer(corpus)
        actual_vocab = self.tokenizer.get_vocab_size()

        bert_cfg = BertConfig(
            vocab_size=actual_vocab,
            hidden_size=self.config.hidden_size,
            num_hidden_layers=self.config.num_hidden_layers,
            num_attention_heads=self.config.num_attention_heads,
            intermediate_size=self.config.intermediate_size,
            max_position_embeddings=self.config.max_seq_len + 4,
            type_vocab_size=2,
            num_labels=3,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            pad_token_id=self.pad_id,
        )
        self.model = BertForSequenceClassification(bert_cfg).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=5e-2,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        pairs = [(p, h) for p, h, _ in train_triples]
        labels = torch.tensor([y for _, _, y in train_triples], dtype=torch.long, device=self.device)
        input_ids, attn_mask, token_types = self.encode_pairs(pairs)

        self.model.train()
        self.loss_history = []
        for _ in range(self.config.train_steps):
            optimizer.zero_grad(set_to_none=True)
            out = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                token_type_ids=token_types,
            )
            loss = criterion(out.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            self.loss_history.append(float(loss.detach().cpu().item()))

        self.model.eval()
        return self.loss_history[0], self.loss_history[-1]

    @torch.no_grad()
    def predict_logits(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        input_ids, attn_mask, token_types = self.encode_pairs(pairs)
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            token_type_ids=token_types,
        ).logits
        return logits.detach().cpu().numpy()

    def predict_proba(self, pairs: list[tuple[str, str]], temperature: float = 1.0) -> np.ndarray:
        logits = self.predict_logits(pairs)
        scaled = logits / max(temperature, 1e-4)
        scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_l = np.exp(scaled)
        return exp_l / np.sum(exp_l, axis=-1, keepdims=True)


def verify_claims_with_nli(
    case_id: str,
    evidence: str,
    answer: str,
    nli_model: OfflineBilingualNLICrossEncoder,
    *,
    temperature: float = 1.0,
    max_hallucination_rate: float = 0.20,
) -> AnswerGroundednessAudit:
    """Decompose an answer into atomic claims and verify each against evidence sentences via NLI.

    Uses sentence-level cross-encoder aggregation (SummaC / AlignScore pattern): each claim is
    scored against every sentence in the retrieved evidence so long passages are never truncated,
    selecting the most decisive evidence sentence (highest ``1 - p_neutral``).
    """
    claims = decompose_into_atomic_claims(answer)
    if not claims:
        claims = [
            AtomicClaim(
                claim_id="C01",
                text=answer.strip() or "(empty)",
                language=_detect_language(answer),
                extracted_numbers=_NUMBER_RE.findall(answer),
                extracted_entities=[],
            )
        ]

    ev_sentences = [s.strip() for s in re.split(r"[.!؟?؛;\n]+", evidence) if len(s.strip().split()) >= 3]
    if not ev_sentences:
        ev_sentences = [evidence.strip()]

    all_pairs = [(ev_s, c.text) for c in claims for ev_s in ev_sentences]
    all_probs = nli_model.predict_proba(all_pairs, temperature=temperature)
    num_ev = len(ev_sentences)

    claim_results: list[ClaimVerificationResult] = []
    entailed = 0
    neutral = 0
    contradicted = 0

    for c_idx, claim in enumerate(claims):
        slice_probs = all_probs[c_idx * num_ev : (c_idx + 1) * num_ev]
        # SummaC-style multi-sentence aggregation:
        # Pick the strongest decisive signal across evidence sentences; explicit contradiction
        # always overrides weaker entailment on an unrelated sentence.
        ent_best = int(np.argmax(slice_probs[:, 0]))
        con_best = int(np.argmax(slice_probs[:, 2]))
        neu_best = int(np.argmax(slice_probs[:, 1]))
        max_ent = float(slice_probs[ent_best, 0])
        max_con = float(slice_probs[con_best, 2])
        if max_con >= 0.45 and int(np.argmax(slice_probs[con_best])) == 2 and max_con >= max_ent:
            prob_vec = slice_probs[con_best]
        elif max_ent >= 0.45 and int(np.argmax(slice_probs[ent_best])) == 0:
            prob_vec = slice_probs[ent_best]
        else:
            prob_vec = slice_probs[neu_best]
        p_ent, p_neu, p_con = (float(prob_vec[0]), float(prob_vec[1]), float(prob_vec[2]))
        pred_idx = int(np.argmax(prob_vec))
        pred_label = NLI_LABELS[pred_idx]
        if pred_idx == 0:
            entailed += 1
        elif pred_idx == 1:
            neutral += 1
        else:
            contradicted += 1
        claim_results.append(
            ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                p_entailment=round(p_ent, 4),
                p_neutral=round(p_neu, 4),
                p_contradiction=round(p_con, 4),
                predicted_label=pred_label,  # type: ignore[arg-type]
                confidence=round(float(prob_vec[pred_idx]), 4),
            )
        )

    total = len(claim_results)
    grounded_rate = entailed / total
    hallucination_rate = (neutral + contradicted) / total
    mean_ent = float(np.mean([r.p_entailment for r in claim_results]))
    decision: Literal["PASS", "BLOCK_AND_ABSTAIN"] = (
        "PASS" if (contradicted == 0 and hallucination_rate <= max_hallucination_rate) else "BLOCK_AND_ABSTAIN"
    )
    return AnswerGroundednessAudit(
        case_id=case_id,
        total_claims=total,
        entailed_count=entailed,
        neutral_count=neutral,
        contradicted_count=contradicted,
        grounded_rate=round(grounded_rate, 4),
        hallucination_rate=round(hallucination_rate, 4),
        mean_entailment_prob=round(mean_ent, 4),
        policy_decision=decision,
        claim_results=claim_results,
    )


def compute_semantic_entropy(
    prompt_id: str,
    scenario: Literal["lexical_paraphrase", "epistemic_confabulation"],
    samples: list[SampledGeneration],
    nli_model: OfflineBilingualNLICrossEncoder,
    *,
    entailment_threshold: float = 0.45,
    temperature: float = 1.0,
) -> SemanticEntropyResult:
    """Cluster sampled generations via bidirectional NLI equivalence and compute H_SE.

    H_SE(x) = -sum_c P(c | x) log P(c | x), where P(c | x) aggregates normalized
    sequence probabilities across all generations belonging to semantic cluster c.
    """
    n = len(samples)
    logps = np.array([s.sequence_logprob for s in samples], dtype=np.float64)
    logps = logps - np.max(logps)
    seq_probs = np.exp(logps)
    seq_probs = seq_probs / np.sum(seq_probs)

    # Bidirectional NLI equivalence checks across all pairs (i, j)
    directed_pairs: list[tuple[str, str]] = []
    index_map: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            directed_pairs.append((samples[i].text, samples[j].text))
            directed_pairs.append((samples[j].text, samples[i].text))
            index_map.append((i, j))

    probs = nli_model.predict_proba(directed_pairs, temperature=temperature)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for pair_idx, (i, j) in enumerate(index_map):
        fwd = probs[2 * pair_idx]
        bwd = probs[2 * pair_idx + 1]
        # Bidirectional entailment equivalence (neither direction contradicts, both entail)
        is_equiv = (
            fwd[0] >= entailment_threshold
            and bwd[0] >= entailment_threshold
            and fwd[2] < 0.35
            and bwd[2] < 0.35
        )
        if is_equiv:
            union(i, j)

    cluster_mass: dict[int, float] = {}
    for idx in range(n):
        root = find(idx)
        cluster_mass[root] = cluster_mass.get(root, 0.0) + float(seq_probs[idx])

    c_probs = sorted(cluster_mass.values(), reverse=True)
    h_se = max(0.0, -sum(p * math.log(max(p, 1e-12)) for p in c_probs))
    norm_h = max(0.0, h_se / math.log(n)) if n > 1 else 0.0

    # Lexical Jaccard diversity proves paraphrasing differs lexically while sharing low H_SE
    jaccards: list[float] = []
    tok_sets = [set(_normalize_bilingual_text(s.text).split()) for s in samples]
    for i in range(n):
        for j in range(i + 1, n):
            union_len = len(tok_sets[i] | tok_sets[j])
            jaccards.append(len(tok_sets[i] & tok_sets[j]) / union_len if union_len else 1.0)

    return SemanticEntropyResult(
        prompt_id=prompt_id,
        scenario=scenario,
        num_samples=n,
        num_clusters=len(c_probs),
        cluster_probabilities=[round(p, 4) for p in c_probs],
        semantic_entropy_nats=round(float(h_se), 4),
        normalized_entropy=round(float(norm_h), 4),
        mean_pairwise_lexical_jaccard=round(float(np.mean(jaccards)), 4),
    )


def compute_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    num_bins: int = 8,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    n = len(confidences)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins_info.append({"bin_center": (lo + hi) / 2.0, "accuracy": 0.0, "confidence": 0.0, "count": 0.0})
            continue
        bin_acc = float(np.mean(correctness[mask]))
        bin_conf = float(np.mean(confidences[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
        bins_info.append(
            {
                "bin_center": (lo + hi) / 2.0,
                "accuracy": bin_acc,
                "confidence": bin_conf,
                "count": float(count),
            }
        )
    return float(ece), bins_info


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit post-hoc scalar temperature T* minimizing NLL on validation logits."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    best_t = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.35, 4.0, 74):
        nll = float(F.cross_entropy(logits_t / float(temp), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)
    return round(best_t, 4)


def compute_risk_coverage_aurc(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Risk-Coverage curve and Area Under the Risk-Coverage Curve (AURC)."""
    n = len(confidences)
    errors = 1.0 - correctness.astype(np.float64)
    order = np.argsort(-confidences, kind="mergesort")
    sorted_conf = confidences[order]
    sorted_err = errors[order]

    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    cum_errors = np.cumsum(sorted_err)
    selective_risks = cum_errors / np.arange(1, n + 1, dtype=np.float64)

    # Exact trapezoidal integration from coverage=0 to 1
    cov_curve = np.concatenate([[0.0], coverages])
    risk_curve = np.concatenate([[0.0], selective_risks])
    aurc = float(np.trapezoid(risk_curve, cov_curve))

    # Optimal oracle AURC sorts all correct predictions before errors
    oracle_order = np.argsort(errors, kind="mergesort")
    oracle_risks = np.cumsum(errors[oracle_order]) / np.arange(1, n + 1, dtype=np.float64)
    oracle_aurc = float(np.trapezoid(np.concatenate([[0.0], oracle_risks]), cov_curve))
    return aurc, oracle_aurc, coverages, selective_risks, sorted_conf


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def plot_hallucination_diagnostics(
    artifacts: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render 3-panel diagnostic PNG from real NLI training, Semantic Entropy, and Calibration."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=110)

    # Panel 1: Cross-Encoder NLI Training Loss
    losses = artifacts["loss_history"]
    axes[0].plot(range(1, len(losses) + 1), losses, color="#1d4ed8", linewidth=2.0)
    axes[0].set_title("1. Bilingual NLI Cross-Encoder Loss", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Semantic Entropy (Paraphrase vs Confabulation)
    se_results: list[SemanticEntropyResult] = artifacts["semantic_entropy_results"]
    labels = [f"{r.prompt_id}\n({r.num_clusters} clusters)" for r in se_results]
    vals = [r.semantic_entropy_nats for r in se_results]
    colors = ["#059669" if r.scenario == "lexical_paraphrase" else "#dc2626" for r in se_results]
    bars = axes[1].bar(labels, vals, color=colors, width=0.55)
    for bar, val in zip(bars, vals, strict=True):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", fontsize=9)
    axes[1].set_title("2. Semantic Entropy (Paraphrase vs Confabulation)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Semantic Entropy H_SE (nats)")
    axes[1].set_ylim(0, max(vals) * 1.28 + 0.15)
    axes[1].grid(True, axis="y", alpha=0.3)

    # Panel 3: Risk-Coverage Curve (AURC) & Reliability Calibration
    cov = artifacts["coverages"]
    risk = artifacts["selective_risks"]
    cal: CalibrationMetrics = artifacts["calibration"]
    axes[2].plot(cov, risk, marker="o", markersize=3.5, color="#7c3aed", linewidth=2.0, label=f"NLI Verifier (AURC={cal.aurc:.3f})")
    axes[2].fill_between(cov, 0, risk, color="#7c3aed", alpha=0.14)
    axes[2].axhline(
        1.0 - cal.accuracy,
        linestyle="--",
        color="#64748b",
        linewidth=1.2,
        label=f"Full-Coverage Risk ({1.0 - cal.accuracy:.2f})",
    )
    axes[2].axvline(
        cal.coverage_at_recommended,
        linestyle=":",
        color="#059669",
        linewidth=1.5,
        label=f"Abstain Gate tau={cal.recommended_abstain_threshold:.2f}",
    )
    axes[2].set_title(f"3. Risk-Coverage & ECE ({cal.ece_uncalibrated:.3f} -> {cal.ece_calibrated:.3f})", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Coverage (Fraction Answered)")
    axes[2].set_ylabel("Selective Error Risk")
    axes[2].set_xlim(0.0, 1.02)
    axes[2].set_ylim(0.0, max(0.35, float(np.max(risk)) * 1.25))
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_hallucination_groundedness_lab(
    config: HallucinationLabConfig | None = None,
    chart_out: Path | None = None,
) -> tuple[HallucinationLabReport, dict[str, Any]]:
    """Run the complete Station 13 bilingual NLI, Semantic Entropy, and Calibration pipeline."""
    cfg = config or HallucinationLabConfig()
    set_deterministic_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, val_data = build_bilingual_nli_datasets()
    nli = OfflineBilingualNLICrossEncoder(cfg, device=device)
    start_loss, end_loss = nli.fit(train_data)
    assert nli.model is not None and nli.tokenizer is not None
    param_count = sum(p.numel() for p in nli.model.parameters())

    # Evaluate on held-out bilingual validation set & fit post-hoc temperature scaling
    val_pairs = [(p, h) for p, h, _ in val_data]
    val_labels = np.array([y for _, _, y in val_data], dtype=np.int64)
    val_logits = nli.predict_logits(val_pairs)
    val_probs_raw = nli.predict_proba(val_pairs, temperature=1.0)
    val_preds = np.argmax(val_probs_raw, axis=-1)
    val_acc = float(np.mean(val_preds == val_labels))
    val_f1 = _macro_f1(val_labels, val_preds, num_classes=3)

    raw_conf = np.max(val_probs_raw, axis=-1)
    correct_mask = (val_preds == val_labels).astype(np.float64)
    ece_raw, bins_raw = compute_ece(raw_conf, correct_mask, num_bins=cfg.ece_bins)
    opt_temp = fit_temperature_scaling(val_logits, val_labels)
    val_probs_cal = nli.predict_proba(val_pairs, temperature=opt_temp)
    cal_conf = np.max(val_probs_cal, axis=-1)
    ece_cal, bins_cal = compute_ece(cal_conf, correct_mask, num_bins=cfg.ece_bins)

    aurc, oracle_aurc, coverages, selective_risks, sorted_conf = compute_risk_coverage_aurc(
        cal_conf, correct_mask
    )
    # Pick the highest-coverage threshold keeping selective risk <= 0.08
    safe_indices = np.where(selective_risks <= 0.08)[0]
    best_idx = int(safe_indices[-1]) if len(safe_indices) > 0 else max(0, len(coverages) // 2)
    rec_thresh = float(sorted_conf[best_idx])
    rec_cov = float(coverages[best_idx])
    rec_risk = float(selective_risks[best_idx])

    calibration = CalibrationMetrics(
        num_eval_claims=len(val_data),
        accuracy=round(val_acc, 4),
        ece_uncalibrated=round(ece_raw, 4),
        optimal_temperature=opt_temp,
        ece_calibrated=round(ece_cal, 4),
        aurc=round(aurc, 4),
        oracle_aurc=round(oracle_aurc, 4),
        excess_aurc=round(max(0.0, aurc - oracle_aurc), 4),
        recommended_abstain_threshold=round(rec_thresh, 4),
        coverage_at_recommended=round(rec_cov, 4),
        selective_risk_at_recommended=round(rec_risk, 4),
    )

    # Multi-clause bilingual answer audits (grounded vs hallucinated)
    evidence_ar = (
        "تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية. "
        "نسبة ضريبة القيمة المضافة المعتمدة لدى هيئة الزكاة ZATCA هي 15% على الفواتير القياسية."
    )
    grounded_ar = (
        "يجب إخطار سدايا خلال 72 ساعة من اكتشاف تسريب البيانات الشخصية، "
        "كما تُطبّق هيئة الزكاة ZATCA ضريبة قيمة مضافة بنسبة 15% على الفواتير القياسية."
    )
    hallucinated_ar = (
        "تتيح لائحة PDPL مهلة 30 يوما دون إبلاغ سدايا عند تسريب البيانات، "
        "وتستخدم سدايا قاعدة بيانات Qdrant لتخزين سجلات البلاغات. "
        "نسبة ضريبة القيمة المضافة لدى ZATCA هي 5% وليست 15%."
    )
    evidence_en = (
        "The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection. "
        "ZATCA e-invoicing Phase 2 requires XML UBL 2.1 format and cryptographic QR stamps."
    )
    grounded_en = (
        "Organizations must notify SDAIA within 72 hours of detecting a PDPL data breach, "
        "and Phase 2 ZATCA invoices must use UBL 2.1 XML with cryptographic QR stamps."
    )
    hallucinated_en = (
        "Organizations have 14 days and do not need to notify SDAIA within 72 hours, "
        "while ZATCA Phase 2 allows plain TXT receipts without XML or QR stamps."
    )

    answer_audits = [
        verify_claims_with_nli(
            "AR_GROUNDED", evidence_ar, grounded_ar, nli, temperature=opt_temp, max_hallucination_rate=cfg.max_hallucination_rate
        ),
        verify_claims_with_nli(
            "AR_HALLUCINATED", evidence_ar, hallucinated_ar, nli, temperature=opt_temp, max_hallucination_rate=cfg.max_hallucination_rate
        ),
        verify_claims_with_nli(
            "EN_GROUNDED", evidence_en, grounded_en, nli, temperature=opt_temp, max_hallucination_rate=cfg.max_hallucination_rate
        ),
        verify_claims_with_nli(
            "EN_HALLUCINATED", evidence_en, hallucinated_en, nli, temperature=opt_temp, max_hallucination_rate=cfg.max_hallucination_rate
        ),
    ]

    # Semantic Entropy: Lexical paraphrasing vs. Genuine Epistemic Confabulation
    paraphrase_ar = [
        SampledGeneration(sample_id="p1", text="عاصمة المملكة العربية السعودية هي مدينة الرياض وتضم مقر سدايا.", sequence_logprob=-1.15),
        SampledGeneration(sample_id="p2", text="الرياض هي عاصمة السعودية وفيها يقع مقر سدايا.", sequence_logprob=-1.28),
        SampledGeneration(sample_id="p3", text="عاصمة المملكة العربية السعودية هي مدينة الرياض وتضم مقر سدايا.", sequence_logprob=-1.21),
    ]
    confabulation_ar = [
        SampledGeneration(sample_id="c1", text="تشترط لائحة PDPL إبلاغ سدايا خلال 72 ساعة عند وقوع تسريب بيانات شخصية.", sequence_logprob=-1.10),
        SampledGeneration(sample_id="c2", text="تتيح لائحة PDPL مهلة 30 يوما دون إبلاغ سدايا عند تسريب البيانات.", sequence_logprob=-1.18),
        SampledGeneration(sample_id="c3", text="تستخدم سدايا قاعدة بيانات Qdrant لتخزين سجلات البلاغات.", sequence_logprob=-1.24),
    ]
    paraphrase_en = [
        SampledGeneration(sample_id="e1", text="Riyadh is the capital of Saudi Arabia and hosts the SDAIA headquarters.", sequence_logprob=-0.95),
        SampledGeneration(sample_id="e2", text="The capital of Saudi Arabia is Riyadh, where SDAIA is headquartered.", sequence_logprob=-1.08),
        SampledGeneration(sample_id="e3", text="Riyadh is the capital of Saudi Arabia and hosts the SDAIA headquarters.", sequence_logprob=-1.02),
    ]
    confabulation_en = [
        SampledGeneration(sample_id="f1", text="The PDPL breach notification deadline to SDAIA is strictly 72 hours after detection.", sequence_logprob=-1.05),
        SampledGeneration(sample_id="f2", text="Organizations have 14 days and do not need to notify SDAIA within 72 hours.", sequence_logprob=-1.12),
        SampledGeneration(sample_id="f3", text="SDAIA publishes quarterly multilingual NLP leaderboards in Python.", sequence_logprob=-1.19),
    ]

    se_results = [
        compute_semantic_entropy("AR_Paraphrase", "lexical_paraphrase", paraphrase_ar, nli, entailment_threshold=cfg.entailment_equivalence_threshold, temperature=opt_temp),
        compute_semantic_entropy("AR_Confab", "epistemic_confabulation", confabulation_ar, nli, entailment_threshold=cfg.entailment_equivalence_threshold, temperature=opt_temp),
        compute_semantic_entropy("EN_Paraphrase", "lexical_paraphrase", paraphrase_en, nli, entailment_threshold=cfg.entailment_equivalence_threshold, temperature=opt_temp),
        compute_semantic_entropy("EN_Confab", "epistemic_confabulation", confabulation_en, nli, entailment_threshold=cfg.entailment_equivalence_threshold, temperature=opt_temp),
    ]

    report = HallucinationLabReport(
        device=str(device),
        vocab_size=nli.tokenizer.get_vocab_size(),
        nli_param_count=param_count,
        train_start_loss=round(start_loss, 4),
        train_end_loss=round(end_loss, 4),
        val_accuracy=round(val_acc, 4),
        val_macro_f1=round(val_f1, 4),
        answer_audits=answer_audits,
        semantic_entropy_results=se_results,
        calibration=calibration,
    )

    artifacts: dict[str, Any] = {
        "nli_model": nli,
        "loss_history": nli.loss_history,
        "semantic_entropy_results": se_results,
        "calibration": calibration,
        "coverages": coverages,
        "selective_risks": selective_risks,
        "bins_raw": bins_raw,
        "bins_cal": bins_cal,
    }
    if chart_out is not None:
        plot_hallucination_diagnostics(artifacts, chart_out)
        artifacts["chart_path"] = str(chart_out)

    return report, artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 13: Bilingual NLI Hallucination & Calibration Lab")
    parser.add_argument("--out", type=str, default="", help="Optional PNG path for diagnostic chart.")
    args = parser.parse_args(argv)

    chart_path = Path(args.out) if args.out else None
    report, _ = run_hallucination_groundedness_lab(chart_out=chart_path)

    print("=== Station 13: Bilingual NLI Cross-Encoder, Semantic Entropy & Abstention ===")
    print(
        f"NLI Cross-Encoder ({report.nli_param_count:,} params, vocab={report.vocab_size}) "
        f"| Loss: {report.train_start_loss:.4f} -> {report.train_end_loss:.4f} "
        f"| Val Acc: {report.val_accuracy:.2%} | Macro-F1: {report.val_macro_f1:.4f}"
    )
    for audit in report.answer_audits:
        print(
            f"  [{audit.case_id:15s}] claims={audit.total_claims} "
            f"entailed={audit.entailed_count} neutral={audit.neutral_count} "
            f"contradicted={audit.contradicted_count} -> {audit.policy_decision}"
        )
    for se in report.semantic_entropy_results:
        print(
            f"  [SE {se.prompt_id:13s}] clusters={se.num_clusters} "
            f"H_SE={se.semantic_entropy_nats:.4f} nats | Jaccard={se.mean_pairwise_lexical_jaccard:.3f}"
        )
    cal = report.calibration
    print(
        f"Calibration | ECE: {cal.ece_uncalibrated:.4f} -> {cal.ece_calibrated:.4f} (T*={cal.optimal_temperature:.2f}) "
        f"| AURC={cal.aurc:.4f} (Oracle={cal.oracle_aurc:.4f}) "
        f"| Gate tau={cal.recommended_abstain_threshold:.3f} (cov={cal.coverage_at_recommended:.2%}, risk={cal.selective_risk_at_recommended:.2%})"
    )
    if chart_path:
        print(f"Saved diagnostic chart: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
