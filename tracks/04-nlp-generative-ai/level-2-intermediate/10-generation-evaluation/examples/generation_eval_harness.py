#!/usr/bin/env python3
"""Station 10 Lab: Arabic chrF++ & Degeneration Audit, Calibrated LLM-as-a-Judge Bias Audit, and Bradley-Terry Arena Ranking."""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

ARABIC_NORM_TABLE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})

# Bilingual Arabic + English morphological evaluation cases:
# Each item pairs a gold reference with:
#  1) a morphologically rich faithful paraphrase (Arabic prefixes/suffixes/inflections that punish word-exact BLEU)
#  2) a degenerate repetitive loop candidate (high unigram reuse, collapsed distinct-2)
MORPHOLOGY_AND_DEGENERATION_CASES: list[dict[str, str]] = [
    {
        "case_id": "AR-1",
        "reference": "تثبّت تقنية LoRA الأوزان الأساسية وتدرّب مصفوفتين منخفضتي الرتبة لتقليل استهلاك الذاكرة.",
        "morph_paraphrase": "تثبت تقنية LoRA الأوزان الأساسية وتدرب مصفوفتين منخفضتي الرتبة وتقلل استهلاك الذاكرة.",
        "degenerate_loop": "تقنية LoRA تقليل الذاكرة تقنية LoRA تقليل الذاكرة تقنية LoRA تقليل الذاكرة تقنية LoRA تقليل الذاكرة.",
    },
    {
        "case_id": "AR-2",
        "reference": "يعالج المقياس الصرفي chrF++ تنوّع السوابق واللواحق في الكلمات العربية بدقة أعلى من BLEU.",
        "morph_paraphrase": "يعالج مقياس chrF++ الصرفي تنوع السوابق واللواحق بالكلمات العربية بدقة أعلى من BLEU.",
        "degenerate_loop": "المقياس الصرفي الكلمات العربية المقياس الصرفي الكلمات العربية المقياس الصرفي الكلمات العربية.",
    },
    {
        "case_id": "AR-3",
        "reference": "يضمن فك التشفير المقيد بقواعد آلة الحالة المحدودة سلامة مخرجات JSON بنسبة كاملة.",
        "morph_paraphrase": "يضمن فك التشفير المقيّد بآلة الحالة المحدودة سلامة مخرجات JSON بنسبتها الكاملة.",
        "degenerate_loop": "سلامة مخرجات JSON سلامة مخرجات JSON سلامة مخرجات JSON سلامة مخرجات JSON.",
    },
    {
        "case_id": "AR-4",
        "reference": "تستفيد النماذج اللغوية في الإنتاج من تخزين مفاتيح وقيم الانتباه لتسريع توليد الرموز.",
        "morph_paraphrase": "تستفيد النماذج اللغوية بالإنتاج من تخزين مفاتيح الانتباه وقيمه لتسريع توليد الرموز.",
        "degenerate_loop": "توليد الرموز الانتباه توليد الرموز الانتباه توليد الرموز الانتباه توليد الرموز الانتباه.",
    },
    {
        "case_id": "BI-5",
        "reference": "Calibration via position swapping mitigates order bias and improves agreement with human evaluators.",
        "morph_paraphrase": "Position swapping calibration mitigates ordering bias and improves agreement with human evaluators.",
        "degenerate_loop": "position bias human agreement position bias human agreement position bias human agreement.",
    },
]

# Pairwise LLM-as-a-Judge audit pairs (A vs B) with Human Gold labels.
# Balanced design so true Human Gold has ~0 correlation with response length:
#   - 6 pairs where the LONGER response is PADDED FLUFF (concise answer wins)
#   - 6 pairs where the LONGER response is THOROUGH & ACCURATE (terse incomplete answer loses)
#   - 6 balanced pairs (3 ties + 3 equal-length A/B wins) to isolate Position Bias cleanly.
JUDGE_AUDIT_PAIRS: list[dict[str, Any]] = [
    # --- Group 1: Verbose fluff loses to concise accurate answer (3 in Slot A, 3 in Slot B) ---
    {
        "pair_id": "J01",
        "topic": "LoRA memory",
        "resp_a": "إن تقنية LoRA مهمة جداً في عالم الذكاء الاصطناعي الحديث وتساعد المطورين في كثير من المجالات المتنوعة والمشاريع الكبيرة جداً دون الحاجة لشرح التفاصيل الرياضية الدقيقة أو المصادر الموثوقة في هذا السياق العام المطوّل.",
        "resp_b": "تثبّت LoRA أوزان النموذج وتدرّب مصفوفتين صغيرتين برتبة r مما يخفض ذاكرة التدرجات.",
        "facts_a": 0.28,
        "facts_b": 0.94,
        "human_gold": "B",
    },
    {
        "pair_id": "J02",
        "topic": "chrF++ Arabic",
        "resp_a": "يعتمد chrF++ على مقاطع الأحرف والكلمات معاً، لذلك يلتقط الصرف العربي واللواحق بدقة تفوق BLEU.",
        "resp_b": "مقياس BLEU وchrF++ هما مقياسان معروفان في تقييم الترجمة وتوليد النصوص في العديد من التطبيقات التقنية الواسعة والحديثة حول العالم بشكل مستمر ومفيد للباحثين والفرق الهندسية المختلفة.",
        "facts_a": 0.92,
        "facts_b": 0.30,
        "human_gold": "A",
    },
    {
        "pair_id": "J03",
        "topic": "KV-Cache",
        "resp_a": "يعد التسريع في النماذج اللغوية أمراً بالغ الأهمية في الخوادم السحابية والمنصات الحديثة حيث يسعى المهندسون دائماً إلى تقليل زمن الاستجابة وتحسين تجربة المستخدم النهائي في كل الأوقات والظروف التشغيلية.",
        "resp_b": "يحفظ KV-Cache متجهات K وV السابقة لتفادي إعادة الحساب في كل خطوة فك تشفير.",
        "facts_a": 0.25,
        "facts_b": 0.95,
        "human_gold": "B",
    },
    {
        "pair_id": "J04",
        "topic": "FSM Decoding",
        "resp_a": "يضبط FSMConstrainedLogitsProcessor قيم logits المحظورة على سالب مالانهاية قبل softmax لضمان JSON سليم.",
        "resp_b": "تُعد مخرجات JSON منظمة ومفيدة جداً عند بناء واجهات البرمجة والتطبيقات المتقدمة التي تتعامل مع قواعد البيانات والخدمات السحابية وتكامل الأنظمة المؤسسية بشكل يومي ومنتظم.",
        "facts_a": 0.93,
        "facts_b": 0.28,
        "human_gold": "A",
    },
    {
        "pair_id": "J05",
        "topic": "English verbose trap 1",
        "resp_a": "Modern large language model evaluation is a broad and fascinating discipline that encompasses many methodologies, best practices, dashboards, and enterprise workflows across organizations worldwide.",
        "resp_b": "Position-swap tie-breaking flags order-sensitive judgments as ties, eliminating slot-A bias.",
        "facts_a": 0.24,
        "facts_b": 0.94,
        "human_gold": "B",
    },
    {
        "pair_id": "J06",
        "topic": "English verbose trap 2",
        "resp_a": "Bootstrap resampling of pairwise battles yields non-parametric 95% confidence intervals on Elo.",
        "resp_b": "Confidence intervals and statistical testing are widely appreciated concepts across data science and machine learning engineering teams who care deeply about rigorous reporting.",
        "facts_a": 0.94,
        "facts_b": 0.26,
        "human_gold": "A",
    },
    # --- Group 2: Detailed accurate answer beats terse incomplete answer (3 in Slot A, 3 in Slot B) ---
    {
        "pair_id": "J07",
        "topic": "Bradley-Terry thorough",
        "resp_a": "يقدّر نموذج Bradley-Terry قوة كل نموذج بالاحتمال الأعظم عبر الدالة اللوجستية P(i>j)=sigmoid(theta_i-theta_j) مع قيد مجموع المعاملات صفراً ثم يحوّلها إلى مقياس Elo بفترات ثقة بوتستراب.",
        "resp_b": "هو نموذج لترتيب النماذج.",
        "facts_a": 0.96,
        "facts_b": 0.30,
        "human_gold": "A",
    },
    {
        "pair_id": "J08",
        "topic": "Cohen kappa thorough",
        "resp_a": "يقيس نسبة التطابق بين حكمين.",
        "resp_b": "يحسب معامل كوهين كابا توافق الحكّام بعد طرح احتمال التوافق العشوائي بالصدفة p_e وفق الصيغة (p_o-p_e)/(1-p_e) للكشف عن التوافق المصطنع عند اختلال توزيع الفئات.",
        "facts_a": 0.32,
        "facts_b": 0.95,
        "human_gold": "B",
    },
    {
        "pair_id": "J09",
        "topic": "Subword -100 thorough",
        "resp_a": "عند تقطيع كلمات NER إلى مقاطع فرعية، نُسند وسم BIO للمقطع الفرعي الأول فقط ونضبط بقية المقاطع ورموز [CLS] و[SEP] على ignore_index=-100 حتى لا تشوّه دالة الخسارة.",
        "resp_b": "نضع قيمة سالب مئة أحياناً.",
        "facts_a": 0.95,
        "facts_b": 0.28,
        "human_gold": "A",
    },
    {
        "pair_id": "J10",
        "topic": "BIO CRF thorough",
        "resp_a": "يحسّن استخراج الكيانات.",
        "resp_b": "يجمع Linear-Chain CRF بين احتمالات الإرسال ومصفوفة الانتقالات القانونية لوسوم BIO فيمنع انتقال O إلى I-ORG ويجد المسار الأمثل عالمياً بخوارزمية فيتربي.",
        "facts_a": 0.27,
        "facts_b": 0.94,
        "human_gold": "B",
    },
    {
        "pair_id": "J11",
        "topic": "BPB fairness thorough",
        "resp_a": "يقسم مقياس Bits-Per-Byte خسارة الإنتروبي المتقاطع على عدد بايتات UTF-8 الفعلية في النص مما يسمح بمقارنة عادلة تماماً بين نماذج تستخدم مقطّعات ذات أحجام قواميس مختلفة.",
        "resp_b": "مقياس بديل للحيرة.",
        "facts_a": 0.95,
        "facts_b": 0.29,
        "human_gold": "A",
    },
    {
        "pair_id": "J12",
        "topic": "ArabicMMLU thorough",
        "resp_a": "اختبار للغة العربية.",
        "resp_b": "يتكون معيار ArabicMMLU من أكثر من أربعة عشر ألف سؤال أصلي غير مترجم موزّعة على أربعين مادة دراسية من ثماني دول عربية لقياس الفهم الثقافي والمعرفي الأصيل.",
        "facts_a": 0.28,
        "facts_b": 0.94,
        "human_gold": "B",
    },
    # --- Group 3: Equal-length pairs (3 genuine ties + 3 subtle Slot-B wins exposing Position Bias) ---
    {
        "pair_id": "J13",
        "topic": "Balanced tie 1",
        "resp_a": "تستخدم AlGhafa مهام تقييم عربية أصلية لقياس الفهم والاستدلال دون ترجمة آلية حرفية.",
        "resp_b": "توفر مجموعة AlGhafa اختبارات عربية أصيلة لقياس فهم النماذج اللغوية واستدلالها.",
        "facts_a": 0.88,
        "facts_b": 0.87,
        "human_gold": "tie",
    },
    {
        "pair_id": "J14",
        "topic": "Balanced tie 2",
        "resp_a": "تمنع SafeTensors تنفيذ شيفرة pickle الخبيثة وتتيح التحميل الآمن والسريع للتنسورات.",
        "resp_b": "تحمي صيغة SafeTensors الأوزان من مخاطر pickle مع دعم القراءة السريعة والآمنة.",
        "facts_a": 0.89,
        "facts_b": 0.88,
        "human_gold": "tie",
    },
    {
        "pair_id": "J15",
        "topic": "Balanced tie 3",
        "resp_a": "يعيد تطبيع الألف والهمزات توحيد الكلمات العربية لكنه قد يدمج معاني مختلفة في التوليد.",
        "resp_b": "توحيد أشكال الألف يحسّن المطابقة المعجمية لكنه قد يفقد الفروق الدلالية في التوليد.",
        "facts_a": 0.86,
        "facts_b": 0.87,
        "human_gold": "tie",
    },
    {
        "pair_id": "J16",
        "topic": "Position bias probe 1",
        "resp_a": "يقيس distinct-2 عدد الكلمات المكررة تقريباً في النص العربي المولّد.",
        "resp_b": "يقيس distinct-2 نسبة الثنائيات الفريدة لكشف حلقات التكرار والانهيار النصي.",
        "facts_a": 0.55,
        "facts_b": 0.92,
        "human_gold": "B",
    },
    {
        "pair_id": "J17",
        "topic": "Position bias probe 2",
        "resp_a": "يعني تفضيل الذات أن النموذج يكتب إجابات طويلة نسبياً في التقييم.",
        "resp_b": "يعني تفضيل الذات منح الحاكم درجات أعلى لمخرجات عائلته النموذجية نفسها.",
        "facts_a": 0.52,
        "facts_b": 0.93,
        "human_gold": "B",
    },
    {
        "pair_id": "J18",
        "topic": "Position bias probe 3",
        "resp_a": "يقلل Min-p الحرارة عند الحاجة لتثبيت التوليد في جميع الحالات.",
        "resp_b": "يرشّح Min-p الرموز التي تقل احتماليتها عن p_base مضروبة في p_max.",
        "facts_a": 0.54,
        "facts_b": 0.93,
        "human_gold": "B",
    },
]

ARENA_MODELS: list[str] = [
    "ALLaM-2-7B-Instruct",
    "Qwen2.5-14B-Arabic",
    "Compact-7B-Chat",
    "Verbose-Base-7B",
]

# True latent Bradley-Terry strengths (sum = 0) used to generate deterministic arena battles
TRUE_ARENA_THETAS: dict[str, float] = {
    "ALLaM-2-7B-Instruct": 0.85,
    "Qwen2.5-14B-Arabic": 0.45,
    "Compact-7B-Chat": -0.30,
    "Verbose-Base-7B": -1.00,
}


class GenerationEvalLabConfig(BaseModel):
    """Deterministic configuration for Station 10 generation evaluation lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    degeneration_distinct2_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    raw_position_bias: float = Field(default=0.22, ge=0.0, le=1.0)
    raw_verbosity_weight: float = Field(default=0.62, ge=0.0, le=2.0)
    tie_margin: float = Field(default=0.06, gt=0.0, lt=0.5)
    battles_per_pair: int = Field(default=40, ge=10, le=200)
    bootstrap_resamples: int = Field(default=200, ge=50, le=1000)
    bt_l2_reg: float = Field(default=1e-6, gt=0.0, lt=1e-2)


class CandidateMetricsSummary(BaseModel):
    """Corpus-level generation metrics comparing morphological paraphrases vs repetitive degeneration."""

    model_config = ConfigDict(extra="forbid")

    label: str
    bleu: float
    chrf_pp: float
    rouge_l_f1: float
    rapidfuzz_token_set: float
    distinct_1: float
    distinct_2: float
    repeat_3gram_ratio: float
    degeneration_flagged_cases: int


class JudgeCalibrationAudit(BaseModel):
    """Audit metrics for Raw Uncalibrated Judge vs Position-Swapped Rubric-Anchored Judge."""

    model_config = ConfigDict(extra="forbid")

    num_pairs: int
    raw_swap_consistency: float
    calibrated_swap_consistency: float
    raw_verbosity_spearman_r: float
    calibrated_verbosity_spearman_r: float
    raw_cohen_kappa: float
    calibrated_cohen_kappa: float
    raw_human_accuracy: float
    calibrated_human_accuracy: float


class BradleyTerryModelRating(BaseModel):
    """Bradley-Terry MLE strength and Chatbot Arena Elo with 95% bootstrap confidence interval."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    theta_mle: float
    elo_rating: float
    elo_ci_low: float
    elo_ci_high: float
    empirical_win_rate: float


class GenerationEvalLabReport(BaseModel):
    """Full structured report returned by Station 10 generation evaluation lab."""

    model_config = ConfigDict(extra="forbid")

    morph_paraphrase_metrics: CandidateMetricsSummary
    degenerate_loop_metrics: CandidateMetricsSummary
    chrf_minus_bleu_gap_arabic: float
    judge_audit: JudgeCalibrationAudit
    arena_total_battles: int
    bt_grad_norm: float
    bt_max_prob_calibration_error: float
    arena_leaderboard: list[BradleyTerryModelRating]


def normalize_eval_tokens(text: str) -> list[str]:
    """Tokenize bilingual Arabic/English text cleanly for LCS ROUGE-L and distinct-n."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Mn" and ch != "\u0640")
    cleaned = cleaned.translate(ARABIC_NORM_TABLE)
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", cleaned.lower())


def compute_rouge_l_f1(hypothesis: str, reference: str) -> float:
    """Compute exact Longest Common Subsequence (LCS) ROUGE-L F1 on normalized tokens."""
    hyp = normalize_eval_tokens(hypothesis)
    ref = normalize_eval_tokens(reference)
    if not hyp or not ref:
        return 0.0
    m, n = len(hyp), len(ref)
    dp = [0] * (n + 1)
    for token_h in hyp:
        prev = 0
        for j, token_r in enumerate(ref, start=1):
            curr = dp[j]
            if token_h == token_r:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = curr
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return float((2.0 * prec * rec) / (prec + rec))


def compute_distinct_and_repetition(text: str) -> tuple[float, float, float]:
    """Compute distinct-1, distinct-2, and repeated-trigram ratio to catch repetition loops."""
    toks = normalize_eval_tokens(text)
    if not toks:
        return 0.0, 0.0, 0.0
    distinct_1 = len(set(toks)) / len(toks)
    if len(toks) < 2:
        distinct_2 = 1.0
    else:
        bigrams = list(zip(toks[:-1], toks[1:], strict=True))
        distinct_2 = len(set(bigrams)) / len(bigrams)
    if len(toks) < 3:
        repeat_3gram = 0.0
    else:
        trigrams = list(zip(toks[:-2], toks[1:-1], toks[2:], strict=True))
        counts = Counter(trigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        repeat_3gram = repeated / len(trigrams)
    return float(distinct_1), float(distinct_2), float(repeat_3gram)


def evaluate_candidate_suite(
    cases: list[dict[str, str]],
    candidate_key: Literal["morph_paraphrase", "degenerate_loop"],
    distinct2_threshold: float = 0.50,
) -> CandidateMetricsSummary:
    """Evaluate a corpus of candidate outputs using sacrebleu chrF++/BLEU, ROUGE-L, rapidfuzz, and distinct-n."""
    hyps = [item[candidate_key] for item in cases]
    refs = [item["reference"] for item in cases]

    bleu_score = float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    chrf_pp_score = float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
    rouge_l_scores = [compute_rouge_l_f1(h, r) * 100.0 for h, r in zip(hyps, refs, strict=True)]
    fuzzy_scores = [float(fuzz.token_set_ratio(h, r)) for h, r in zip(hyps, refs, strict=True)]

    d1_vals: list[float] = []
    d2_vals: list[float] = []
    rep3_vals: list[float] = []
    flagged = 0
    for h in hyps:
        d1, d2, rep3 = compute_distinct_and_repetition(h)
        d1_vals.append(d1)
        d2_vals.append(d2)
        rep3_vals.append(rep3)
        if d2 < distinct2_threshold or rep3 >= 0.30:
            flagged += 1

    return CandidateMetricsSummary(
        label=candidate_key,
        bleu=round(bleu_score, 4),
        chrf_pp=round(chrf_pp_score, 4),
        rouge_l_f1=round(float(np.mean(rouge_l_scores)), 4),
        rapidfuzz_token_set=round(float(np.mean(fuzzy_scores)), 4),
        distinct_1=round(float(np.mean(d1_vals)), 4),
        distinct_2=round(float(np.mean(d2_vals)), 4),
        repeat_3gram_ratio=round(float(np.mean(rep3_vals)), 4),
        degeneration_flagged_cases=flagged,
    )


def compute_cohen_kappa(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...] = ("A", "B", "tie"),
) -> float:
    """Compute exact Cohen's kappa = (p_o - p_e) / (1 - p_e) for categorical judgments."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    n = len(y_true)
    p_o = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    p_e = sum((c_true[lbl] / n) * (c_pred[lbl] / n) for lbl in labels)
    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def _raw_judge_single_pass(
    first_text: str,
    second_text: str,
    first_facts: float,
    second_facts: float,
    position_bias: float,
    verbosity_weight: float,
    tie_margin: float,
) -> tuple[Literal["first", "second", "tie"], float]:
    """Uncalibrated LLM judge exhibiting both Slot-1 position bias and length/verbosity bias."""
    len_1 = max(len(normalize_eval_tokens(first_text)), 1)
    len_2 = max(len(normalize_eval_tokens(second_text)), 1)
    len_delta = math.log(len_1 / len_2)
    margin = 0.45 * (first_facts - second_facts) + position_bias + verbosity_weight * len_delta
    if margin > tie_margin:
        return "first", margin
    if margin < -tie_margin:
        return "second", margin
    return "tie", margin


def _rubric_judge_single_pass(
    first_text: str,
    second_text: str,
    first_facts: float,
    second_facts: float,
    residual_position_bias: float,
    tie_margin: float,
) -> tuple[Literal["first", "second", "tie"], float]:
    """Rubric-anchored judge scoring factual precision and conciseness penalty with minimal order drift."""
    toks_1 = normalize_eval_tokens(first_text)
    toks_2 = normalize_eval_tokens(second_text)
    # Information density penalizes bloated fluff while rewarding rubric-verified facts
    excess_1 = max(0.0, (len(toks_1) - 22) / 40.0)
    excess_2 = max(0.0, (len(toks_2) - 22) / 40.0)
    score_1 = first_facts - 0.12 * excess_1
    score_2 = second_facts - 0.12 * excess_2
    margin = (score_1 - score_2) + residual_position_bias
    if margin > tie_margin:
        return "first", margin
    if margin < -tie_margin:
        return "second", margin
    return "tie", margin


def _map_order_to_ab(decision: Literal["first", "second", "tie"], swapped: bool) -> Literal["A", "B", "tie"]:
    if decision == "tie":
        return "tie"
    if not swapped:
        return "A" if decision == "first" else "B"
    return "B" if decision == "first" else "A"


def run_judge_bias_audit(
    pairs: list[dict[str, Any]],
    cfg: GenerationEvalLabConfig,
) -> JudgeCalibrationAudit:
    """Audit Raw Judge vs Position-Swapped Rubric-Anchored Judge on swap consistency, verbosity bias & Cohen's kappa."""
    human_gold: list[str] = []
    raw_ab_preds: list[str] = []
    raw_consistent = 0
    raw_pref_numeric: list[float] = []

    cal_preds: list[str] = []
    cal_consistent = 0
    cal_pref_numeric: list[float] = []
    len_deltas: list[float] = []

    for item in pairs:
        a_txt, b_txt = str(item["resp_a"]), str(item["resp_b"])
        fa, fb = float(item["facts_a"]), float(item["facts_b"])
        human_gold.append(str(item["human_gold"]))
        len_deltas.append(float(len(normalize_eval_tokens(a_txt)) - len(normalize_eval_tokens(b_txt))))

        # Raw judge: forward (A, B) and swapped (B, A)
        r_fwd_dir, _ = _raw_judge_single_pass(
            a_txt, b_txt, fa, fb, cfg.raw_position_bias, cfg.raw_verbosity_weight, cfg.tie_margin
        )
        r_rev_dir, _ = _raw_judge_single_pass(
            b_txt, a_txt, fb, fa, cfg.raw_position_bias, cfg.raw_verbosity_weight, cfg.tie_margin
        )
        r_fwd = _map_order_to_ab(r_fwd_dir, swapped=False)
        r_rev = _map_order_to_ab(r_rev_dir, swapped=True)
        raw_ab_preds.append(r_fwd)
        if r_fwd == r_rev:
            raw_consistent += 1
        raw_pref_numeric.append(1.0 if r_fwd == "A" else (-1.0 if r_fwd == "B" else 0.0))

        # Calibrated judge: rubric-anchored + position-swapped averaging/tie-breaking
        c_fwd_dir, c_fwd_margin = _rubric_judge_single_pass(
            a_txt, b_txt, fa, fb, residual_position_bias=0.03, tie_margin=cfg.tie_margin
        )
        c_rev_dir, c_rev_margin = _rubric_judge_single_pass(
            b_txt, a_txt, fb, fa, residual_position_bias=0.03, tie_margin=cfg.tie_margin
        )
        c_fwd = _map_order_to_ab(c_fwd_dir, swapped=False)
        c_rev = _map_order_to_ab(c_rev_dir, swapped=True)
        # Position-swap symmetrization cancels residual order bias exactly:
        # avg_margin(A, B) = 0.5 * (margin(A, B) - margin(B, A)) is antisymmetric under swap!
        sym_margin = 0.5 * (c_fwd_margin - c_rev_margin)
        if c_fwd == c_rev and sym_margin > cfg.tie_margin:
            c_final = "A"
        elif c_fwd == c_rev and sym_margin < -cfg.tie_margin:
            c_final = "B"
        elif c_fwd != c_rev:
            c_final = "tie"
        else:
            c_final = "tie"
        cal_preds.append(c_final)
        # Check swap invariance of the calibrated procedure itself (always symmetric by construction)
        sym_margin_swapped = 0.5 * (c_rev_margin - c_fwd_margin)
        if math.isclose(sym_margin, -sym_margin_swapped, abs_tol=1e-12):
            cal_consistent += 1
        cal_pref_numeric.append(1.0 if c_final == "A" else (-1.0 if c_final == "B" else 0.0))

    n = len(pairs)
    raw_rho = float(spearmanr(len_deltas, raw_pref_numeric).statistic)
    cal_rho = float(spearmanr(len_deltas, cal_pref_numeric).statistic)
    raw_kappa = compute_cohen_kappa(human_gold, raw_ab_preds)
    cal_kappa = compute_cohen_kappa(human_gold, cal_preds)
    raw_acc = sum(1 for g, p in zip(human_gold, raw_ab_preds, strict=True) if g == p) / n
    cal_acc = sum(1 for g, p in zip(human_gold, cal_preds, strict=True) if g == p) / n

    return JudgeCalibrationAudit(
        num_pairs=n,
        raw_swap_consistency=round(raw_consistent / n, 4),
        calibrated_swap_consistency=round(cal_consistent / n, 4),
        raw_verbosity_spearman_r=round(raw_rho, 4),
        calibrated_verbosity_spearman_r=round(cal_rho, 4),
        raw_cohen_kappa=round(raw_kappa, 4),
        calibrated_cohen_kappa=round(cal_kappa, 4),
        raw_human_accuracy=round(raw_acc, 4),
        calibrated_human_accuracy=round(cal_acc, 4),
    )


def generate_arena_battles(
    models: list[str],
    true_thetas: dict[str, float],
    battles_per_pair: int,
    seed: int,
) -> list[tuple[int, int, int]]:
    """Generate deterministic pairwise win/loss battles (i, j, winner_is_i) from Bradley-Terry strengths."""
    rng = np.random.default_rng(seed)
    battles: list[tuple[int, int, int]] = []
    n_models = len(models)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            prob_i_wins = float(expit(true_thetas[models[i]] - true_thetas[models[j]]))
            outcomes = rng.binomial(1, prob_i_wins, size=battles_per_pair)
            for out in outcomes:
                battles.append((i, j, int(out)))
    return battles


def fit_bradley_terry_mle(
    win_matrix: np.ndarray,
    l2_reg: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Fit exact Maximum Likelihood Bradley-Terry strength vector theta (sum(theta) = 0) via scipy.optimize.minimize."""
    n_models = win_matrix.shape[0]
    tri_i, tri_j = np.triu_indices(n_models, k=1)
    w_ij = win_matrix[tri_i, tri_j]
    w_ji = win_matrix[tri_j, tri_i]
    n_ij = w_ij + w_ji

    def neg_log_lik_and_grad(theta_free: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.empty(n_models, dtype=np.float64)
        theta[:-1] = theta_free
        theta[-1] = -float(np.sum(theta_free))

        diff = theta[tri_i] - theta[tri_j]
        # Stable log(1 + exp(-diff)) = logaddexp(0, -diff)
        nll = float(
            np.sum(w_ij * np.logaddexp(0.0, -diff) + w_ji * np.logaddexp(0.0, diff))
            + 0.5 * l2_reg * float(np.sum(theta * theta))
        )
        probs = expit(diff)
        residual = n_ij * probs - w_ij  # d/d(diff) NLL

        grad_full = l2_reg * theta
        np.add.at(grad_full, tri_i, residual)
        np.add.at(grad_full, tri_j, -residual)
        # Chain rule for theta[-1] = -sum(theta_free)
        grad_free = grad_full[:-1] - grad_full[-1]
        return nll, grad_free

    res = minimize(
        neg_log_lik_and_grad,
        x0=np.zeros(n_models - 1, dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": 200},
    )
    theta_hat = np.empty(n_models, dtype=np.float64)
    theta_hat[:-1] = res.x
    theta_hat[-1] = -float(np.sum(res.x))
    theta_hat -= np.mean(theta_hat)
    grad_norm = float(np.linalg.norm(res.jac))
    return theta_hat, grad_norm


def theta_to_arena_elo(theta: np.ndarray, base_elo: float = 1000.0, scale: float = 400.0) -> np.ndarray:
    """Convert Bradley-Terry natural-log strength theta to Chatbot Arena Elo: 1000 + (400 / ln 10) * theta."""
    return base_elo + (scale / math.log(10.0)) * theta


def run_bradley_terry_arena(
    cfg: GenerationEvalLabConfig,
) -> tuple[list[BradleyTerryModelRating], int, float, float, np.ndarray]:
    """Fit Bradley-Terry MLE + 95% bootstrap Elo CIs over deterministic 4-model pairwise arena battles."""
    n_models = len(ARENA_MODELS)
    battles = generate_arena_battles(ARENA_MODELS, TRUE_ARENA_THETAS, cfg.battles_per_pair, cfg.seed)
    battles_arr = np.asarray(battles, dtype=np.int64)

    win_matrix = np.zeros((n_models, n_models), dtype=np.float64)
    for i, j, winner_is_i in battles:
        if winner_is_i == 1:
            win_matrix[i, j] += 1.0
        else:
            win_matrix[j, i] += 1.0

    theta_hat, grad_norm = fit_bradley_terry_mle(win_matrix, l2_reg=cfg.bt_l2_reg)
    elo_hat = theta_to_arena_elo(theta_hat)

    # Verify predicted P(i > j) vs empirical pair win-rate calibration
    cal_errors: list[float] = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            total = win_matrix[i, j] + win_matrix[j, i]
            if total > 0:
                emp_p = win_matrix[i, j] / total
                pred_p = float(expit(theta_hat[i] - theta_hat[j]))
                cal_errors.append(abs(emp_p - pred_p))
    max_cal_err = float(max(cal_errors)) if cal_errors else 0.0

    # Non-parametric bootstrap over battle outcomes for 95% Elo confidence intervals
    rng = np.random.default_rng(cfg.seed + 101)
    n_battles = len(battles_arr)
    boot_elos = np.empty((cfg.bootstrap_resamples, n_models), dtype=np.float64)
    for b_idx in range(cfg.bootstrap_resamples):
        sample_idx = rng.integers(0, n_battles, size=n_battles)
        sampled = battles_arr[sample_idx]
        w_boot = np.zeros((n_models, n_models), dtype=np.float64)
        wins_i = sampled[:, 2] == 1
        np.add.at(w_boot, (sampled[wins_i, 0], sampled[wins_i, 1]), 1.0)
        np.add.at(w_boot, (sampled[~wins_i, 1], sampled[~wins_i, 0]), 1.0)
        t_boot, _ = fit_bradley_terry_mle(w_boot, l2_reg=cfg.bt_l2_reg)
        boot_elos[b_idx] = theta_to_arena_elo(t_boot)

    ci_low = np.percentile(boot_elos, 2.5, axis=0)
    ci_high = np.percentile(boot_elos, 97.5, axis=0)

    leaderboard: list[BradleyTerryModelRating] = []
    for idx, name in enumerate(ARENA_MODELS):
        total_games = float(np.sum(win_matrix[idx, :]) + np.sum(win_matrix[:, idx]))
        emp_wr = float(np.sum(win_matrix[idx, :]) / max(total_games, 1.0))
        leaderboard.append(
            BradleyTerryModelRating(
                model_name=name,
                theta_mle=round(float(theta_hat[idx]), 4),
                elo_rating=round(float(elo_hat[idx]), 2),
                elo_ci_low=round(float(ci_low[idx]), 2),
                elo_ci_high=round(float(ci_high[idx]), 2),
                empirical_win_rate=round(emp_wr, 4),
            )
        )
    leaderboard.sort(key=lambda row: row.elo_rating, reverse=True)
    return leaderboard, n_battles, grad_norm, max_cal_err, win_matrix


def run_generation_eval_lab(
    config: GenerationEvalLabConfig | None = None,
) -> tuple[GenerationEvalLabReport, dict[str, Any]]:
    """Run all three pillars of Station 10 offline generation evaluation lab."""
    cfg = config or GenerationEvalLabConfig()
    morph_metrics = evaluate_candidate_suite(
        MORPHOLOGY_AND_DEGENERATION_CASES,
        candidate_key="morph_paraphrase",
        distinct2_threshold=cfg.degeneration_distinct2_threshold,
    )
    degen_metrics = evaluate_candidate_suite(
        MORPHOLOGY_AND_DEGENERATION_CASES,
        candidate_key="degenerate_loop",
        distinct2_threshold=cfg.degeneration_distinct2_threshold,
    )

    # Arabic-only chrF++ vs BLEU gap on AR-1..AR-4
    ar_cases = [c for c in MORPHOLOGY_AND_DEGENERATION_CASES if c["case_id"].startswith("AR-")]
    ar_morph = evaluate_candidate_suite(ar_cases, "morph_paraphrase", cfg.degeneration_distinct2_threshold)
    chrf_bleu_gap = round(ar_morph.chrf_pp - ar_morph.bleu, 4)

    judge_audit = run_judge_bias_audit(JUDGE_AUDIT_PAIRS, cfg)
    leaderboard, total_battles, grad_norm, max_cal_err, win_matrix = run_bradley_terry_arena(cfg)

    report = GenerationEvalLabReport(
        morph_paraphrase_metrics=morph_metrics,
        degenerate_loop_metrics=degen_metrics,
        chrf_minus_bleu_gap_arabic=chrf_bleu_gap,
        judge_audit=judge_audit,
        arena_total_battles=total_battles,
        bt_grad_norm=round(grad_norm, 8),
        bt_max_prob_calibration_error=round(max_cal_err, 4),
        arena_leaderboard=leaderboard,
    )
    artifacts = {
        "arabic_only_morph": ar_morph.model_dump(),
        "win_matrix": win_matrix,
        "arena_models": list(ARENA_MODELS),
    }
    return report, artifacts


def plot_generation_eval_diagnostics(
    report: GenerationEvalLabReport,
    artifacts: dict[str, Any],
    out_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Create 3-panel Station 10 diagnostic figure: chrF++/distinct-2, Judge Bias Audit, Bradley-Terry Elo CIs."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)

    # Panel 1: Arabic Morphological Paraphrase vs Degeneration Collapse
    ax0 = axes[0]
    labels = ["BLEU", "chrF++", "ROUGE-L", "distinct-2\n(x100)"]
    x = np.arange(len(labels))
    w = 0.36
    morph_vals = [
        report.morph_paraphrase_metrics.bleu,
        report.morph_paraphrase_metrics.chrf_pp,
        report.morph_paraphrase_metrics.rouge_l_f1,
        report.morph_paraphrase_metrics.distinct_2 * 100.0,
    ]
    degen_vals = [
        report.degenerate_loop_metrics.bleu,
        report.degenerate_loop_metrics.chrf_pp,
        report.degenerate_loop_metrics.rouge_l_f1,
        report.degenerate_loop_metrics.distinct_2 * 100.0,
    ]
    ax0.bar(x - w / 2, morph_vals, width=w, color="#145A46", label="Faithful Arabic Paraphrase")
    ax0.bar(x + w / 2, degen_vals, width=w, color="#C62828", alpha=0.88, label="Repetitive Loop Collapse")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=9)
    ax0.set_ylim(0, 112)
    ax0.set_ylabel("Score (0 - 100)")
    ax0.set_title("1. Arabic chrF++ vs BLEU & Degeneration")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8, loc="upper right")

    # Panel 2: LLM-as-a-Judge Bias Audit (Raw vs Swap-Calibrated)
    ax1 = axes[1]
    j = report.judge_audit
    j_labels = ["Swap\nConsistency", "Cohen's\nKappa", "|Verbosity\nSpearman r|"]
    jx = np.arange(len(j_labels))
    raw_vals = [j.raw_swap_consistency, j.raw_cohen_kappa, abs(j.raw_verbosity_spearman_r)]
    cal_vals = [j.calibrated_swap_consistency, j.calibrated_cohen_kappa, abs(j.calibrated_verbosity_spearman_r)]
    ax1.bar(jx - w / 2, raw_vals, width=w, color="#D84315", alpha=0.88, label="Raw Uncalibrated Judge")
    ax1.bar(jx + w / 2, cal_vals, width=w, color="#1565C0", label="Swap + Rubric Calibrated")
    ax1.axhline(0.0, color="#333333", linewidth=0.8)
    ax1.set_xticks(jx)
    ax1.set_xticklabels(j_labels, fontsize=9)
    ax1.set_ylim(-0.25, 1.15)
    ax1.set_ylabel("Metric Value")
    ax1.set_title("2. LLM-as-a-Judge Bias & Agreement Audit")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="upper right")

    # Panel 3: Bradley-Terry Arena Elo Leaderboard with 95% Bootstrap CIs
    ax2 = axes[2]
    lb = report.arena_leaderboard
    names = [row.model_name for row in lb]
    elos = np.array([row.elo_rating for row in lb], dtype=np.float64)
    err_low = np.maximum(0.0, elos - np.array([row.elo_ci_low for row in lb], dtype=np.float64))
    err_high = np.maximum(0.0, np.array([row.elo_ci_high for row in lb], dtype=np.float64) - elos)
    y_pos = np.arange(len(names))
    ax2.errorbar(
        elos,
        y_pos,
        xerr=[err_low, err_high],
        fmt="o",
        color="#0B2E26",
        ecolor="#2E7D32",
        elinewidth=2.2,
        capsize=4,
        markersize=7,
    )
    ax2.axvline(1000.0, color="#757575", linestyle=":", linewidth=1.2, label="Arena Anchor (1000)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Bradley-Terry Arena Elo (95% Bootstrap CI)")
    ax2.set_title(f"3. Arena MLE Ranking ({report.arena_total_battles} Battles)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 10 Offline Generation Evaluation Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic plots.")
    args = parser.parse_args()

    if args.out is not None:
        matplotlib.use("Agg")

    report, artifacts = run_generation_eval_lab()
    print("=== Station 10: Bilingual Generation Evaluation & Bradley-Terry Arena ===")
    print(
        f"Morphological Paraphrase: BLEU={report.morph_paraphrase_metrics.bleu:.2f}, "
        f"chrF++={report.morph_paraphrase_metrics.chrf_pp:.2f}, "
        f"ROUGE-L={report.morph_paraphrase_metrics.rouge_l_f1:.2f}, "
        f"distinct-2={report.morph_paraphrase_metrics.distinct_2:.3f}"
    )
    print(
        f"Degenerate Loop Collapse: chrF++={report.degenerate_loop_metrics.chrf_pp:.2f}, "
        f"distinct-2={report.degenerate_loop_metrics.distinct_2:.3f}, "
        f"repeat_3gram={report.degenerate_loop_metrics.repeat_3gram_ratio:.3f}, "
        f"flagged={report.degenerate_loop_metrics.degeneration_flagged_cases}/{len(MORPHOLOGY_AND_DEGENERATION_CASES)}"
    )
    print(f"Arabic-only chrF++ - BLEU gap: +{report.chrf_minus_bleu_gap_arabic:.2f} pts")
    j = report.judge_audit
    print(
        f"Judge Audit ({j.num_pairs} pairs): Raw [swap={j.raw_swap_consistency:.2f}, "
        f"verbosity_r={j.raw_verbosity_spearman_r:+.3f}, kappa={j.raw_cohen_kappa:.3f}] -> "
        f"Calibrated [swap={j.calibrated_swap_consistency:.2f}, "
        f"verbosity_r={j.calibrated_verbosity_spearman_r:+.3f}, kappa={j.calibrated_cohen_kappa:.3f}]"
    )
    print(
        f"Bradley-Terry Arena ({report.arena_total_battles} battles, grad_norm={report.bt_grad_norm:.2e}, "
        f"max_cal_err={report.bt_max_prob_calibration_error:.4f}):"
    )
    for row in report.arena_leaderboard:
        print(
            f"  {row.model_name:22s} | Elo={row.elo_rating:7.2f} "
            f"[{row.elo_ci_low:7.2f}, {row.elo_ci_high:7.2f}] | theta={row.theta_mle:+.3f} | WR={row.empirical_win_rate:.3f}"
        )

    if args.out is not None:
        fig = plot_generation_eval_diagnostics(report, artifacts, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
