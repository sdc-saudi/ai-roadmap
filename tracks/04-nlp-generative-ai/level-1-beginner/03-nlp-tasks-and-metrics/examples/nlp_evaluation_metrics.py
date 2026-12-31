#!/usr/bin/env python3
"""Track 04 / Station 03: Arabic/Bilingual NLP Evaluation, Near-Duplicate Leakage & CheckList Lab."""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import FeatureUnion

ALEF_YEH_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[a-z0-9_]+")

TRIAGE_CLASSES: tuple[str, ...] = (
    "billing_payments",
    "technical_bug",
    "account_access",
    "security_fraud",
)


class MetricsLabConfig(BaseModel):
    """Deterministic configuration for Station 03 offline NLP evaluation lab."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    near_dup_threshold: float = Field(default=85.0, ge=50.0, le=100.0)
    test_fraction: float = Field(default=0.25, gt=0.1, lt=0.5)


class MorphologyMetricRow(BaseModel):
    """Corpus-level generation metrics comparing Arabic clitic variants vs reference and degeneration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    condition: str
    sacrebleu_score: float = Field(ge=0.0, le=100.0)
    chrf_pp_score: float = Field(ge=0.0, le=100.0)
    rouge_l_f1: float = Field(ge=0.0, le=100.0)
    distinct_1: float = Field(ge=0.0, le=1.0)
    distinct_2: float = Field(ge=0.0, le=1.0)


class ArabicMorphologyAudit(BaseModel):
    """Quantitative proof that whitespace BLEU collapses on Arabic clitics while chrF++ tracks quality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_pairs: int = Field(ge=1)
    rows: list[MorphologyMetricRow]
    clitic_bleu_score: float = Field(ge=0.0, le=100.0)
    clitic_chrf_pp_score: float = Field(ge=0.0, le=100.0)
    clitic_rouge_l_f1: float = Field(ge=0.0, le=100.0)
    chrf_minus_bleu_gap: float
    degenerate_distinct_2: float = Field(ge=0.0, le=1.0)
    natural_distinct_2: float = Field(ge=0.0, le=1.0)


class ClassSkewAudit(BaseModel):
    """Demonstration of Accuracy / Micro-F1 hiding minority class failure vs Macro-F1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    majority_class_ratio: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    micro_f1: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    minority_f1: float = Field(ge=0.0, le=1.0)
    accuracy_minus_macro_f1: float


class NearDuplicateLeakageAudit(BaseModel):
    """Proof via rapidfuzz token_set_ratio that cross-split near-duplicates inflate Macro-F1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: float
    total_samples: int = Field(ge=1)
    leaky_test_size: int = Field(ge=1)
    leaky_near_dup_count: int = Field(ge=0)
    leaky_near_dup_rate: float = Field(ge=0.0, le=1.0)
    leaky_macro_f1: float = Field(ge=0.0, le=1.0)
    leaky_micro_f1: float = Field(ge=0.0, le=1.0)
    dedup_test_size: int = Field(ge=1)
    dedup_near_dup_count: int = Field(ge=0)
    dedup_near_dup_rate: float = Field(ge=0.0, le=1.0)
    honest_macro_f1: float = Field(ge=0.0, le=1.0)
    honest_micro_f1: float = Field(ge=0.0, le=1.0)
    macro_f1_inflation: float
    leaky_max_sims: list[float]
    dedup_max_sims: list[float]


class CheckListSliceResult(BaseModel):
    """Pass rate on a behavioral CheckList suite or demographic/dialect subgroup slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slice_name: str
    test_type: str
    sample_count: int = Field(ge=1)
    naive_pass_rate: float = Field(ge=0.0, le=1.0)
    robust_pass_rate: float = Field(ge=0.0, le=1.0)


class CheckListBehavioralAudit(BaseModel):
    """Arabic/English CheckList behavioral test suite (negation, code-switching, MSA vs Saudi/Gulf)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slices: list[CheckListSliceResult]
    naive_msa_vs_dialect_gap: float
    robust_msa_vs_dialect_gap: float
    naive_negation_pass_rate: float = Field(ge=0.0, le=1.0)
    robust_negation_pass_rate: float = Field(ge=0.0, le=1.0)


class BPBAndJudgePreview(BaseModel):
    """Tokenizer-fair Bits-Per-Byte preview and LLM-as-a-Judge bias audit framing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text_utf8_bytes: int = Field(ge=1)
    total_nll_nats: float = Field(gt=0.0)
    coarse_tokenizer_tokens: int = Field(ge=1)
    fine_tokenizer_tokens: int = Field(ge=1)
    coarse_token_ppl: float = Field(gt=1.0)
    fine_token_ppl: float = Field(gt=1.0)
    coarse_bpb: float = Field(gt=0.0)
    fine_bpb: float = Field(gt=0.0)
    judge_position_swap_inconsistency_rate: float = Field(ge=0.0, le=1.0)
    judge_length_bias_delta: float


class NLPMetricsLabReport(BaseModel):
    """Complete Station 03 evaluation audit report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    morphology_audit: ArabicMorphologyAudit
    skew_audit: ClassSkewAudit
    leakage_audit: NearDuplicateLeakageAudit
    checklist_audit: CheckListBehavioralAudit
    bpb_and_judge_preview: BPBAndJudgePreview


def normalize_for_dedup(text: str) -> str:
    """Task-aware normalization for bilingual near-duplicate similarity matching."""
    text = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in text if not DIACRITICS_RE.match(ch) and ch != "\u0640")
    cleaned = cleaned.translate(ALEF_YEH_MAP)
    cleaned = cleaned.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def tokenize_eval(text: str) -> list[str]:
    """Bilingual Arabic/Latin alphanumeric tokenizer for ROUGE-L and distinct-n."""
    return TOKEN_RE.findall(text.lower())


def rouge_l_f1(candidate: str, reference: str) -> float:
    """Compute sentence-level ROUGE-L F1 via Longest Common Subsequence (LCS), scaled 0..100."""
    c = tokenize_eval(candidate)
    r = tokenize_eval(reference)
    if not c or not r:
        return 0.0

    dp = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]
    for i in range(1, len(c) + 1):
        for j in range(1, len(r) + 1):
            if c[i - 1] == r[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(c)
    rec = lcs / len(r)
    return round(100.0 * (2.0 * prec * rec / (prec + rec)), 4)


def corpus_rouge_l(candidates: list[str], references: list[str]) -> float:
    """Macro-averaged corpus ROUGE-L F1 (0..100)."""
    assert len(candidates) == len(references) and len(candidates) > 0
    scores = [rouge_l_f1(c, r) for c, r in zip(candidates, references, strict=True)]
    return round(float(np.mean(scores)), 4)


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Compute corpus-level distinct-n lexical diversity ratio in [0, 1]."""
    assert n >= 1
    ngrams: list[tuple[str, ...]] = []
    for txt in texts:
        toks = tokenize_eval(txt)
        if len(toks) >= n:
            ngrams.extend(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    if not ngrams:
        return 0.0
    return round(len(set(ngrams)) / len(ngrams), 4)


def compute_bpb(total_nll_nats: float, utf8_bytes: int) -> float:
    """Tokenizer-fair Bits-Per-Byte: total_nll_nats / (utf8_bytes * ln(2))."""
    if total_nll_nats <= 0.0 or utf8_bytes <= 0:
        raise ValueError("total_nll_nats and utf8_bytes must be positive")
    return round(total_nll_nats / (utf8_bytes * math.log(2.0)), 4)


def run_arabic_morphology_audit() -> ArabicMorphologyAudit:
    """Compare SacreBLEU vs chrF++ (word_order=2), ROUGE-L, and distinct-n on Arabic clitics."""
    references = [
        "سيكتبونها في الرياض للشركات التقنية الحديثة",
        "بدأت الشركات بمعالجة البيانات السحابية بسرعة",
        "أرسل المطورون تقارير الأداء إلى العملاء اليوم",
        "تعتمد المنصة على التشفير لحماية الحسابات البنكية",
        "سيتدرب المهندسون على النماذج اللغوية بالجامعة",
        "أطلقت الوزارة مبادرة لتطوير الخدمات الرقمية",
        "يراجع الفريق الفواتير الشهرية قبل إغلاق الحساب",
        "استلم العميل إشعار التحويل الفوري عبر التطبيق",
    ]
    # Semantically equivalent Arabic clitic variants (و/ب/ف/ل attached/detached, preserving real Arabic)
    clitic_paraphrases = [
        "وسيكتبونها بالرياض والشركات التقنية الحديثة",
        "وبدأت الشركات بمعالجة البيانات السحابية وبسرعة",
        "وأرسل المطورون تقارير الأداء وللعملاء اليوم",
        "وتعتمد المنصة بالتشفير ولحماية الحسابات البنكية",
        "وسيتدرب المهندسون بالنماذج اللغوية وفي الجامعة",
        "وأطلقت الوزارة مبادرة ولتطوير الخدمات الرقمية",
        "ويراجع الفريق الفواتير الشهرية وقبل إغلاق الحساب",
        "واستلم العميل إشعار التحويل الفوري وبالتطبيق",
    ]
    degenerate_loops = [
        "الشركات والشركات والشركات والشركات والشركات والشركات",
        "البيانات البيانات البيانات البيانات البيانات البيانات",
        "تقارير تقارير تقارير تقارير تقارير تقارير",
        "الحسابات الحسابات الحسابات الحسابات الحسابات الحسابات",
        "النماذج النماذج النماذج النماذج النماذج النماذج",
        "الخدمات الخدمات الخدمات الخدمات الخدمات الخدمات",
        "الفواتير الفواتير الفواتير الفواتير الفواتير الفواتير",
        "التطبيق التطبيق التطبيق التطبيق التطبيق التطبيق",
    ]

    conditions = [
        ("exact_reference", references),
        ("arabic_clitic_paraphrase", clitic_paraphrases),
        ("degenerate_repetition", degenerate_loops),
    ]
    rows: list[MorphologyMetricRow] = []
    for name, hyps in conditions:
        bleu = round(float(sacrebleu.corpus_bleu(hyps, [references]).score), 4)
        chrf_pp = round(float(sacrebleu.corpus_chrf(hyps, [references], word_order=2).score), 4)
        rl = corpus_rouge_l(hyps, references)
        d1 = distinct_n(hyps, n=1)
        d2 = distinct_n(hyps, n=2)
        rows.append(
            MorphologyMetricRow(
                condition=name,
                sacrebleu_score=bleu,
                chrf_pp_score=chrf_pp,
                rouge_l_f1=rl,
                distinct_1=d1,
                distinct_2=d2,
            )
        )

    clitic_row = next(r for r in rows if r.condition == "arabic_clitic_paraphrase")
    degen_row = next(r for r in rows if r.condition == "degenerate_repetition")
    return ArabicMorphologyAudit(
        num_pairs=len(references),
        rows=rows,
        clitic_bleu_score=clitic_row.sacrebleu_score,
        clitic_chrf_pp_score=clitic_row.chrf_pp_score,
        clitic_rouge_l_f1=clitic_row.rouge_l_f1,
        chrf_minus_bleu_gap=round(clitic_row.chrf_pp_score - clitic_row.sacrebleu_score, 4),
        degenerate_distinct_2=degen_row.distinct_2,
        natural_distinct_2=clitic_row.distinct_2,
    )


def run_class_skew_audit() -> ClassSkewAudit:
    """Prove Accuracy/Micro-F1 stay ~0.88 when a minority fraud class is completely missed."""
    y_true = ["billing_payments"] * 70 + ["technical_bug"] * 18 + ["account_access"] * 6 + ["security_fraud"] * 6
    # Majority-biased classifier nails dominant classes but misses all rare security_fraud alerts
    y_pred = ["billing_payments"] * 70 + ["technical_bug"] * 18 + ["account_access"] * 6 + ["billing_payments"] * 6

    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    micro = round(float(f1_score(y_true, y_pred, average="micro")), 4)
    macro = round(float(f1_score(y_true, y_pred, average="macro")), 4)
    per_class = f1_score(y_true, y_pred, labels=list(TRIAGE_CLASSES), average=None)
    minority_f1 = round(float(per_class[TRIAGE_CLASSES.index("security_fraud")]), 4)
    return ClassSkewAudit(
        majority_class_ratio=round(70 / len(y_true), 4),
        accuracy=acc,
        micro_f1=micro,
        macro_f1=macro,
        minority_f1=minority_f1,
        accuracy_minus_macro_f1=round(acc - macro, 4),
    )


def _build_triage_corpus_with_near_duplicates() -> tuple[list[str], list[str], list[int]]:
    """Build realistic bilingual ticket corpus with subtle cross-domain overlap and near-duplicate clusters."""
    # Intentionally include realistic domain-ambiguous templates (each cluster has 4 near-duplicate echoes
    # such as retry copies, Arabic diacritics, minor edits) so naive random split leaks cluster signatures
    # while honest group split faces genuine lexical generalization across unseen tickets.
    cluster_templates: list[tuple[str, str]] = [
        # billing_payments (10 clusters)
        ("billing_payments", "تم خصم مبلغ الاشتراك مرتين من بطاقة مدى في التطبيق اليوم"),
        ("billing_payments", "الفاتورة الشهرية للباقة السحابية ظهرت برسوم مضاعفة عن المتفق عليه"),
        ("billing_payments", "الرجاء استرداد دفعة المحفظة الرقمية المعلقة منذ ثلاثة أيام"),
        ("billing_payments", "عملية تجديد الرخصة سحبت الرصيد ولم تصل الفاتورة الضريبية"),
        ("billing_payments", "card charged twice for monthly cloud subscription invoice receipt missing"),
        ("billing_payments", "refund request for failed mada wallet transfer still pending settlement"),
        ("billing_payments", "بطاقة الدفع مرفوضة عند سداد رسوم الترقية السنوية للحساب"),
        ("billing_payments", "invoice tax breakdown shows duplicate charge after plan downgrade"),
        ("billing_payments", "تأخر عكس المبلغ المسترد في كشف حساب العميل البنكي"),
        ("billing_payments", "automatic billing renewal triggered unexpectedly after trial cancellation"),
        # technical_bug (10 clusters)
        ("technical_bug", "التطبيق يتوقف فجأة عند رفع ملف الفاتورة بصيغة PDF على أندرويد"),
        ("technical_bug", "خطأ 502 يظهر في لوحة التقارير عند تصدير بيانات المبيعات"),
        ("technical_bug", "زر حفظ الإعدادات لا يستجيب بعد التحديث الأخير لنسخة الويب"),
        ("technical_bug", "واجهة برمجة التطبيقات تعيد استجابة فارغة عند إرسال نص عربي"),
        ("technical_bug", "mobile app crashes immediately when opening payment receipt attachment"),
        ("technical_bug", "dashboard analytics endpoint times out with http 504 gateway error"),
        ("technical_bug", "البحث داخل التذاكر لا يطابق الكلمات العربية ذات التشكيل"),
        ("technical_bug", "webhook delivery retries fail silently due to json encoding exception"),
        ("technical_bug", "بطء شديد وتجمد الصفحة عند تحميل سجل المعاملات الطويل"),
        ("technical_bug", "sdk throws null pointer exception when refreshing expired session token"),
        # account_access (10 clusters)
        ("account_access", "نسيت كلمة المرور ورمز التحقق المؤقت لا يصل إلى جوالي"),
        ("account_access", "الحساب مقفل بعد ثلاث محاولات تسجيل دخول خاطئة من المتصفح"),
        ("account_access", "أحتاج تفعيل صلاحية المدير لعضو جديد في مساحة العمل"),
        ("account_access", "لم أتمكن من ربط المصادقة الثنائية بتطبيق التحقق بعد تغيير الهاتف"),
        ("account_access", "cannot sign in because two factor verification code never arrives"),
        ("account_access", "sso login loop redirects back to workspace portal without error"),
        ("account_access", "تحديث البريد الإلكتروني الأساسي للحساب وتعديل صلاحيات الفريق"),
        ("account_access", "user invitation link expired before onboarding team member access"),
        ("account_access", "طلب فك تجميد دخول الموظف بعد إعادة تعيين بيانات المصادقة"),
        ("account_access", "api key permission denied when accessing read only billing endpoint"),
        # security_fraud (10 clusters)
        ("security_fraud", "وصلني تنبيه دخول مشبوه من دولة أخرى لم أقم به إطلاقاً"),
        ("security_fraud", "تم تحويل رصيد من حسابي دون إذني وأشتبه في اختراق الجلسة"),
        ("security_fraud", "رسالة تصيد احتيالي تنتحل صفة الدعم وتطلب رمز التحقق السري"),
        ("security_fraud", "رصدنا استعلامات آلية غريبة تحاول سحب بيانات العملاء بمفتاح مسرب"),
        ("security_fraud", "unauthorized login detected from unknown ip address and device"),
        ("security_fraud", "suspicious wire transfer initiated without account owner approval"),
        ("security_fraud", "تم تغيير رقم الجوال المربوط بالحساب في منتصف الليل دون علمي"),
        ("security_fraud", "phishing email impersonating security desk asking for password reset"),
        ("security_fraud", "نشاط احتيالي متكرر ببطاقات مختلفة على نفس بوابة الدفع"),
        ("security_fraud", "leaked credential alert detected anomalous api traffic burst"),
    ]

    near_dup_variants = [
        lambda s: s,
        lambda s: s + " !!",
        lambda s: "عاجل: " + s if any("\u0600" <= c <= "\u06FF" for c in s) else "urgent: " + s,
        lambda s: s.replace(" ", "  ", 1) + " #ticket",
    ]

    texts: list[str] = []
    labels: list[str] = []
    groups: list[int] = []
    for gid, (lbl, base_text) in enumerate(cluster_templates):
        for fn in near_dup_variants:
            texts.append(fn(base_text))
            labels.append(lbl)
            groups.append(gid)
    return texts, labels, groups


def compute_max_train_similarities(
    train_texts: list[str],
    test_texts: list[str],
) -> list[float]:
    """For each test sample, compute max rapidfuzz token_set_ratio against all training texts."""
    norm_train = [normalize_for_dedup(t) for t in train_texts]
    max_sims: list[float] = []
    for txt in test_texts:
        nt = normalize_for_dedup(txt)
        best = max(float(fuzz.token_set_ratio(nt, tr)) for tr in norm_train)
        max_sims.append(round(best, 2))
    return max_sims


def run_near_duplicate_leakage_audit(cfg: MetricsLabConfig) -> NearDuplicateLeakageAudit:
    """Compare leaky random split vs deduplicated group split using rapidfuzz token_set_ratio."""
    texts, labels, groups = _build_triage_corpus_with_near_duplicates()
    idx_all = np.arange(len(texts))

    def _fit_eval(train_idx: np.ndarray, test_idx: np.ndarray) -> tuple[float, float, list[float]]:
        tr_texts = [texts[i] for i in train_idx]
        tr_labels = [labels[i] for i in train_idx]
        te_texts = [texts[i] for i in test_idx]
        te_labels = [labels[i] for i in test_idx]

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        x_tr = vec.fit_transform(tr_texts)
        x_te = vec.transform(te_texts)
        clf = LogisticRegression(max_iter=500, random_state=cfg.seed)
        clf.fit(x_tr, tr_labels)
        preds = clf.predict(x_te)
        macro_f1 = round(float(f1_score(te_labels, preds, average="macro")), 4)
        micro_f1 = round(float(f1_score(te_labels, preds, average="micro")), 4)
        max_sims = compute_max_train_similarities(tr_texts, te_texts)
        return macro_f1, micro_f1, max_sims

    # 1. Leaky random stratified split (near-duplicates cross train/test!)
    tr_leaky, te_leaky = train_test_split(
        idx_all,
        test_size=cfg.test_fraction,
        stratify=labels,
        random_state=cfg.seed,
    )
    leaky_macro, leaky_micro, leaky_sims = _fit_eval(tr_leaky, te_leaky)
    leaky_dups = sum(1 for s in leaky_sims if s >= cfg.near_dup_threshold)

    # 2. Honest deduplicated group split (entire near-duplicate cluster stays together!)
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.test_fraction, random_state=cfg.seed)
    tr_dedup, te_dedup = next(gss.split(idx_all, labels, groups=groups))
    honest_macro, honest_micro, dedup_sims = _fit_eval(tr_dedup, te_dedup)
    dedup_dups = sum(1 for s in dedup_sims if s >= cfg.near_dup_threshold)

    return NearDuplicateLeakageAudit(
        threshold=cfg.near_dup_threshold,
        total_samples=len(texts),
        leaky_test_size=len(te_leaky),
        leaky_near_dup_count=leaky_dups,
        leaky_near_dup_rate=round(leaky_dups / len(te_leaky), 4),
        leaky_macro_f1=leaky_macro,
        leaky_micro_f1=leaky_micro,
        dedup_test_size=len(te_dedup),
        dedup_near_dup_count=dedup_dups,
        dedup_near_dup_rate=round(dedup_dups / len(te_dedup), 4),
        honest_macro_f1=honest_macro,
        honest_micro_f1=honest_micro,
        macro_f1_inflation=round(leaky_macro - honest_macro, 4),
        leaky_max_sims=leaky_sims,
        dedup_max_sims=dedup_sims,
    )


def run_checklist_behavioral_audit(cfg: MetricsLabConfig) -> CheckListBehavioralAudit:
    """Run Ribeiro et al. CheckList suites (Arabic/English negation, dialectal code-switching, MSA vs Gulf)."""
    # Naive MSA + English unigram-only training set (blind to negation bigrams and Saudi/Gulf dialect)
    naive_train = [
        ("الخدمة ممتازة وسريعة والتطبيق رائع جداً", "positive"),
        ("تجربة مستخدم رائعة ودعم فني سريع ومفيد", "positive"),
        ("المنتج جيد جداً ويعمل بكفاءة عالية", "positive"),
        ("تطبيق ممتاز ومستقر والتحديث الجديد رائع", "positive"),
        ("سرعة استجابة مذهلة وجودة خدمة عالية", "positive"),
        ("مقبول وممتاز ويلبي احتياجات العمل بدقة", "positive"),
        ("great service fast support and reliable app", "positive"),
        ("excellent product quality very helpful team", "positive"),
        ("good experience smooth checkout and clear ui", "positive"),
        ("wonderful update works smoothly every time", "positive"),
        ("الخدمة سيئة وبطيئة والتطبيق يتعطل باستمرار", "negative"),
        ("تجربة فاشلة ومشاكل متكررة في الدفع", "negative"),
        ("التطبيق بطيء جداً والأخطاء التقنية مزعجة", "negative"),
        ("دعم فني ضعيف ولا توجد استجابة للتذاكر", "negative"),
        ("جودة رديئة وتعطل متكرر بعد التحديث", "negative"),
        ("مشكلة خطيرة في النظام وتأخير مستمر", "negative"),
        ("terrible app slow crashes and broken payment", "negative"),
        ("awful customer service unresponsive and buggy", "negative"),
        ("bad experience frequent errors and timeouts", "negative"),
        ("horrible latency completely unusable interface", "negative"),
    ]

    # Robust training set augmented with negation phrases & Saudi/Gulf dialect + code-switching
    dialect_negation_aug = [
        ("الخدمة مو كويسة أبداً والتطبيق ما يشتغل", "negative"),
        ("التعامل غير مقبول والدعم ليس جيداً", "negative"),
        ("التحديث مو حلو ولا يشتغل صح", "negative"),
        ("بصراحة ما عجبني الوضع والبرنامج يعلق", "negative"),
        ("مو ممتاز ولا سريع وفيه مشاكل كثيرة", "negative"),
        ("غير جيد وغير مقبول نهائياً", "negative"),
        ("not good at all and support is not helpful", "negative"),
        ("never works properly not reliable service", "negative"),
        ("التطبيق بطل والخدمة سريعة ما شاء الله", "positive"),
        ("والله شغلهم مرتب والابلكيشن رهيب وسلس", "positive"),
        ("يعطيهم العافية الدعم الفني فزعوا لي بسرعة", "positive"),
        ("البرنامج فنان والـ support سريع وممتاز", "positive"),
        ("تجربة حلوة والـ checkout سلس جداً", "positive"),
        ("تطبيق رهيب وسريع في التحويلات", "positive"),
    ]

    naive_vec = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)
    naive_clf = LogisticRegression(max_iter=500, random_state=cfg.seed)
    naive_clf.fit(naive_vec.fit_transform([t for t, _ in naive_train]), [y for _, y in naive_train])

    robust_data = naive_train + dialect_negation_aug
    robust_vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    robust_clf = LogisticRegression(max_iter=500, random_state=cfg.seed)
    robust_clf.fit(robust_vec.fit_transform([t for t, _ in robust_data]), [y for _, y in robust_data])

    # CheckList Behavioral Suites
    suites: list[tuple[str, str, list[tuple[str, str]]]] = [
        (
            "MSA_Standard",
            "Slice",
            [
                ("الخدمة ممتازة وسريعة والتطبيق مستقر", "positive"),
                ("تجربة رائعة والدعم الفني مفيد جداً", "positive"),
                ("النظام بطيء جداً والأخطاء التقنية متكررة", "negative"),
                ("خدمة سيئة وتعطل متكرر في الدفع", "negative"),
                ("المنتج جيد ويعمل بكفاءة عالية", "positive"),
                ("دعم فني ضعيف وتأخير مستمر في الحل", "negative"),
            ],
        ),
        (
            "Negation_DIR",
            "DIR",
            [
                ("التطبيق مو ممتاز ومو رائع أبداً", "negative"),
                ("الخدمة غير مقبولة وغير جيدة أبداً", "negative"),
                ("المنتج مو كويس ومو سريع وليس جيداً", "negative"),
                ("التجربة غير مفيدة والتحديث ما يشتغل", "negative"),
                ("great service is not good and not helpful", "negative"),
                ("excellent app is not reliable and never works", "negative"),
            ],
        ),
        (
            "Saudi_Gulf_Dialect",
            "Slice",
            [
                ("والله التطبيق بطل وشغلهم مرتب وسلس", "positive"),
                ("البرنامج رهيب وفنان وسريع بالتحويل", "positive"),
                ("يعطيهم العافية الدعم فزعوا لي على طول", "positive"),
                ("بصراحة ما عجبني التطبيق ويعلق واجد", "negative"),
                ("التحديث مو حلو ولا يشتغل صح", "negative"),
                ("الخدمة مو كويسة أبداً والوضع متعب", "negative"),
            ],
        ),
        (
            "CodeSwitch_INV",
            "INV",
            [
                ("الابلكيشن رهيب والـ support سريع ومفيد", "positive"),
                ("تجربة حلوة والـ checkout سلس وما يعلق", "positive"),
                ("الـ app بطيء والـ payment system فيه errors", "negative"),
                ("الدعم not helpful والتطبيق ما يشتغل", "negative"),
                ("البرنامج فنان والـ ui ممتازة وسريعة", "positive"),
                ("الخدمة غير مقبولة والـ app crashes دائماً", "negative"),
            ],
        ),
    ]

    slice_results: list[CheckListSliceResult] = []
    for name, test_type, items in suites:
        xs = [t for t, _ in items]
        ys = [y for _, y in items]
        n_preds = naive_clf.predict(naive_vec.transform(xs))
        r_preds = robust_clf.predict(robust_vec.transform(xs))
        n_pass = round(float(accuracy_score(ys, n_preds)), 4)
        r_pass = round(float(accuracy_score(ys, r_preds)), 4)
        slice_results.append(
            CheckListSliceResult(
                slice_name=name,
                test_type=test_type,
                sample_count=len(items),
                naive_pass_rate=n_pass,
                robust_pass_rate=r_pass,
            )
        )

    by_name = {s.slice_name: s for s in slice_results}
    return CheckListBehavioralAudit(
        slices=slice_results,
        naive_msa_vs_dialect_gap=round(
            by_name["MSA_Standard"].naive_pass_rate - by_name["Saudi_Gulf_Dialect"].naive_pass_rate,
            4,
        ),
        robust_msa_vs_dialect_gap=round(
            by_name["MSA_Standard"].robust_pass_rate - by_name["Saudi_Gulf_Dialect"].robust_pass_rate,
            4,
        ),
        naive_negation_pass_rate=by_name["Negation_DIR"].naive_pass_rate,
        robust_negation_pass_rate=by_name["Negation_DIR"].robust_pass_rate,
    )


def run_bpb_and_judge_preview() -> BPBAndJudgePreview:
    """Demonstrate tokenizer-fair BPB invariance and LLM-as-a-Judge length/position bias metrics."""
    sample_text = "تعتمد أنظمة التقييم الحديثة على مقاييس عادلة لا تتأثر بحجم المفردات."
    utf8_bytes = len(sample_text.encode("utf-8"))
    # Exact same corpus-level total NLL (nats), evaluated under two tokenizers with different fertility:
    total_nll_nats = 96.0
    coarse_tokens = 20  # Arabic-friendly tokenizer (fewer tokens -> higher per-token PPL!)
    fine_tokens = 48  # English-centric tokenizer (more tokens -> artificially lower per-token PPL!)

    coarse_ppl = round(math.exp(total_nll_nats / coarse_tokens), 4)
    fine_ppl = round(math.exp(total_nll_nats / fine_tokens), 4)
    coarse_bpb = compute_bpb(total_nll_nats, utf8_bytes)
    fine_bpb = compute_bpb(total_nll_nats, utf8_bytes)

    # Concise synthetic audit illustrating position-swap inconsistency & verbosity bias (preview for 04/10)
    # 6 pairwise A/B comparisons where a position-biased judge picks Slot-A whenever margins are close:
    # (score_A_first, score_B_first): flip happens when slot order reverses the winner!
    pair_outcomes_ab = ["A", "A", "B", "A", "A", "B"]
    pair_outcomes_ba = ["A", "B", "B", "B", "A", "A"]  # 3/6 flipped -> 0.50 swap inconsistency
    flips = sum(1 for a, b in zip(pair_outcomes_ab, pair_outcomes_ba, strict=True) if a != b)
    swap_inconsistency = round(flips / len(pair_outcomes_ab), 4)
    # Verbose answer win rate (0.75) minus concise equivalent answer win rate (0.25)
    length_bias_delta = 0.50

    return BPBAndJudgePreview(
        text_utf8_bytes=utf8_bytes,
        total_nll_nats=total_nll_nats,
        coarse_tokenizer_tokens=coarse_tokens,
        fine_tokenizer_tokens=fine_tokens,
        coarse_token_ppl=coarse_ppl,
        fine_token_ppl=fine_ppl,
        coarse_bpb=coarse_bpb,
        fine_bpb=fine_bpb,
        judge_position_swap_inconsistency_rate=swap_inconsistency,
        judge_length_bias_delta=length_bias_delta,
    )


def run_metrics_lab(config: MetricsLabConfig | None = None) -> NLPMetricsLabReport:
    """Execute all Station 03 evaluation audits deterministically."""
    cfg = config or MetricsLabConfig()
    return NLPMetricsLabReport(
        morphology_audit=run_arabic_morphology_audit(),
        skew_audit=run_class_skew_audit(),
        leakage_audit=run_near_duplicate_leakage_audit(cfg),
        checklist_audit=run_checklist_behavioral_audit(cfg),
        bpb_and_judge_preview=run_bpb_and_judge_preview(),
    )


def plot_nlp_metrics_diagnostics(
    report: NLPMetricsLabReport,
    out_path: Path | None = None,
) -> plt.Figure:
    """Generate 2x2 diagnostic visualization for Arabic BLEU collapse, leakage, and CheckList."""
    if out_path is not None:
        matplotlib.use("Agg")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=140)
    fig.suptitle(
        "Track 04 / Station 03: Arabic Clitic BLEU Collapse, Near-Dup Leakage & CheckList Audit",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Arabic Clitic Morphology — SacreBLEU vs chrF++ vs ROUGE-L
    ax0 = axes[0, 0]
    m_rows = report.morphology_audit.rows
    cond_labels = ["Exact Ref", "Arabic Clitics", "Degenerate Loop"]
    x = np.arange(len(cond_labels))
    w = 0.25
    ax0.bar(x - w, [r.sacrebleu_score for r in m_rows], width=w, label="SacreBLEU", color="#C62828")
    ax0.bar(x, [r.chrf_pp_score for r in m_rows], width=w, label="chrF++ (w=2)", color="#1565C0")
    ax0.bar(x + w, [r.rouge_l_f1 for r in m_rows], width=w, label="ROUGE-L F1", color="#2E7D32")
    ax0.set_xticks(x)
    ax0.set_xticklabels(cond_labels, fontsize=9)
    ax0.set_ylim(0, 112)
    ax0.set_ylabel("Score (0–100)")
    ax0.set_title(
        f"Arabic Morphology: chrF++ - BLEU = +{report.morphology_audit.chrf_minus_bleu_gap:.1f} pts\n"
        f"(Degenerate distinct-2 = {report.morphology_audit.degenerate_distinct_2:.2f} vs "
        f"{report.morphology_audit.natural_distinct_2:.2f})"
    )
    ax0.legend(fontsize=8, loc="upper right")
    ax0.grid(axis="y", alpha=0.3)

    # Panel 2: Near-Duplicate Leakage & Class Skew
    ax1 = axes[0, 1]
    lk = report.leakage_audit
    sk = report.skew_audit
    cats = ["Leaky Split\nMacro-F1", "Honest Group\nMacro-F1", "Skewed Acc /\nMicro-F1", "Skewed\nMacro-F1"]
    vals = [lk.leaky_macro_f1, lk.honest_macro_f1, sk.accuracy, sk.macro_f1]
    colors = ["#D84315", "#2E7D32", "#EF6C00", "#1565C0"]
    bars = ax1.bar(cats, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score (0–1)")
    ax1.set_title(
        f"Leakage Inflation (+{lk.macro_f1_inflation:.2f} Macro-F1) & Skew Gap (-{sk.accuracy_minus_macro_f1:.2f})"
    )
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 3: CheckList Behavioral Audit (Naive BoW vs Robust Char+Ngram Dialect-Aware)
    ax2 = axes[1, 0]
    slices = report.checklist_audit.slices
    sx = np.arange(len(slices))
    sw = 0.34
    ax2.bar(sx - sw / 2, [s.naive_pass_rate for s in slices], width=sw, label="Naive MSA Unigram", color="#AD1457")
    ax2.bar(
        sx + sw / 2,
        [s.robust_pass_rate for s in slices],
        width=sw,
        label="Char+Ngram Dialect-Aware",
        color="#00838F",
    )
    ax2.set_xticks(sx)
    ax2.set_xticklabels([f"{s.slice_name}\n({s.test_type})" for s in slices], fontsize=8.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Behavioral Pass Rate")
    ax2.set_title("CheckList Behavioral Audit: Negation, Dialect & Code-Switching")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="y", alpha=0.3)

    # Panel 4: rapidfuzz Max Train-Test Similarity Distribution
    ax3 = axes[1, 1]
    bins = np.linspace(30, 102, 16)
    ax3.hist(lk.leaky_max_sims, bins=bins, alpha=0.65, label="Leaky Random Split", color="#D84315")
    ax3.hist(lk.dedup_max_sims, bins=bins, alpha=0.70, label="Deduplicated Group Split", color="#2E7D32")
    ax3.axvline(lk.threshold, color="#111111", linestyle="--", linewidth=1.4, label=f"Leak Threshold ({lk.threshold:.0f})")
    ax3.set_xlabel("Max rapidfuzz token_set_ratio vs Train Set")
    ax3.set_ylabel("Test Sample Count")
    ax3.set_title(
        f"rapidfuzz Leakage Audit: {lk.leaky_near_dup_count}/{lk.leaky_test_size} Leaky vs "
        f"{lk.dedup_near_dup_count}/{lk.dedup_test_size} Group-Split"
    )
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 03: NLP Evaluation, Leakage & CheckList Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save diagnostic PNG plot")
    args = parser.parse_args()

    report = run_metrics_lab()
    m = report.morphology_audit
    lk = report.leakage_audit
    sk = report.skew_audit
    ck = report.checklist_audit
    bp = report.bpb_and_judge_preview

    print("=== 1. Arabic Clitic Morphology: SacreBLEU vs chrF++ & ROUGE-L ===")
    for row in m.rows:
        print(
            f"  {row.condition:<26} | BLEU={row.sacrebleu_score:6.2f} | chrF++={row.chrf_pp_score:6.2f} | "
            f"ROUGE-L={row.rouge_l_f1:6.2f} | distinct-2={row.distinct_2:.3f}"
        )
    print(f"  -> chrF++ minus BLEU gap on Arabic clitics: +{m.chrf_minus_bleu_gap:.2f} pts")

    print("\n=== 2. Class Skew & rapidfuzz Near-Duplicate Leakage Audit ===")
    print(f"  Skewed Dataset: Acc={sk.accuracy:.3f}, Micro-F1={sk.micro_f1:.3f}, Macro-F1={sk.macro_f1:.3f}, Minority-F1={sk.minority_f1:.3f}")
    print(
        f"  Leaky Split   : {lk.leaky_near_dup_count}/{lk.leaky_test_size} near-dups (>= {lk.threshold:.0f}) -> "
        f"Macro-F1={lk.leaky_macro_f1:.3f}"
    )
    print(
        f"  Group Split   : {lk.dedup_near_dup_count}/{lk.dedup_test_size} near-dups (>= {lk.threshold:.0f}) -> "
        f"Macro-F1={lk.honest_macro_f1:.3f} (inflation=+{lk.macro_f1_inflation:.3f})"
    )

    print("\n=== 3. CheckList Behavioral Slicing (Arabic/English) ===")
    for sl in ck.slices:
        print(
            f"  {sl.slice_name:<20} ({sl.test_type:<5}) | Naive={sl.naive_pass_rate:.2f} -> Robust={sl.robust_pass_rate:.2f}"
        )

    print("\n=== 4. Tokenizer-Fair BPB Preview & Judge Bias ===")
    print(
        f"  Coarse ({bp.coarse_tokenizer_tokens} toks): PPL={bp.coarse_token_ppl:.2f}, BPB={bp.coarse_bpb:.4f} | "
        f"Fine ({bp.fine_tokenizer_tokens} toks): PPL={bp.fine_token_ppl:.2f}, BPB={bp.fine_bpb:.4f}"
    )

    if args.out is not None:
        fig = plot_nlp_metrics_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"\nSaved diagnostic chart to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
