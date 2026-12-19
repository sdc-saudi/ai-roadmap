#!/usr/bin/env python3
"""Module 05 Example: Rule-based baseline vs TinyNaiveBayes on a 64-ticket bilingual corpus.

Demonstrates:
1. Arabic + English tokenization and lightweight normalization (stdlib-only).
2. Deterministic stratified train/test splitting without data leakage.
3. Exact per-class Precision, Recall, F1, Macro-F1, and Confusion Matrix evaluation.
4. Where deterministic rules beat statistical ML (Saudi VAT 15% arithmetic), where
   TinyNaiveBayes beats brittle keyword rules (paraphrased bilingual support tickets),
   and where OOV/low-confidence tickets signal escalation to an LLM or human review.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

CLASSES: tuple[str, ...] = ("billing", "environment", "git_ops", "ml_eval")

# 64 realistic bilingual (Arabic + English) engineering & support tickets
# Balanced: 16 tickets per class (48 train / 16 test at test_ratio=0.25)
LABELED_TICKETS: tuple[tuple[str, str], ...] = (
    # --- billing (16) ---
    ("request invoice copy with vat breakdown for annual subscription plan", "billing"),
    ("duplicate subscription payment charge appeared on corporate card receipt", "billing"),
    ("refund request for cancelled pro subscription seat payment", "billing"),
    ("update tax registration number on monthly billing payment receipt", "billing"),
    ("corporate card payment method declined during automatic subscription renewal", "billing"),
    ("need itemized billing quotation before finance approves annual plan payment", "billing"),
    ("how to downgrade team subscription plan before next billing renewal", "billing"),
    ("credit note missing after partial subscription order cancellation charge", "billing"),
    ("طلب نسخة من الفاتورة الضريبية لاشتراك الفريق السنوي وسداد الدفع", "billing"),
    ("تم خصم مبلغ الاشتراك مرتين من البطاقة الائتمانية في سجل الدفع", "billing"),
    ("ارغب في استرداد رسوم تجديد الاشتراك التلقائي للباقة السنوية", "billing"),
    ("تحديث الرقم الضريبي في ايصال الدفع الشهري لاشتراك الشركة", "billing"),
    ("فشلت عملية الدفع بالبطاقة عند تجديد اشتراك باقة الفريق", "billing"),
    ("نحتاج عرض سعر مفصل لموافقة قسم المالية على رسوم الاشتراك والباقة", "billing"),
    ("كيف اغير باقة الاشتراك قبل موعد الفوترة والدفع القادم", "billing"),
    ("لم يصل اشعار الدائن بعد الغاء مقعد من باقة الاشتراك السنوية", "billing"),
    # --- environment (16) ---
    ("activate python virtual environment inside linux terminal path", "environment"),
    ("uv sync fails with conflicting python package dependency versions", "environment"),
    ("pip install throws python package wheel build error on ubuntu", "environment"),
    ("wrong python interpreter path selected inside virtual environment", "environment"),
    ("missing dotenv package variable causes local environment startup crash", "environment"),
    ("pin python package dependencies cleanly using pyproject lockfile", "environment"),
    ("module not found error after installing python library package globally", "environment"),
    ("isolated virtualenv python interpreter differs from system package path", "environment"),
    ("تفعيل بيئة بايثون الافتراضية وتثبيت المكتبات داخل طرفية لينكس", "environment"),
    ("تعارض اصدارات الحزم عند تثبيت المكتبات داخل بيئة المشروع", "environment"),
    ("خطا في تثبيت الحزمة والمكتبات داخل بيئة نظام اوبونتو", "environment"),
    ("اختيار مفسر بايثون خاطئ في البيئة يؤدي الى اختفاء المكتبة المثبتة", "environment"),
    ("توقف تشغيل البيئة المحلية بسبب نقص متغير اعدادات وتعارض الحزم", "environment"),
    ("قفل اصدارات الحزم والاعتماديات لتكرار تشغيل بيئة المشروع بثبات", "environment"),
    ("ظهور خطا اختفاء الوحدة رغم تثبيت المكتبة والحزم في البيئة", "environment"),
    ("عزل حزم ومكتبات المشروع داخل بيئة افتراضية لتفادي تعارض الاصدارات", "environment"),
    # --- git_ops (16) ---
    ("resolve merge conflict markers before pushing feature branch commit", "git_ops"),
    ("open pull request with clean branch commit history for review", "git_ops"),
    ("remove leaked env file from git branch commit index safely", "git_ops"),
    ("branch protection blocked direct commit push to main repository", "git_ops"),
    ("configure gitignore rules for repository weights before commit push", "git_ops"),
    ("rebase local feature branch commits cleanly on top of main repository", "git_ops"),
    ("github push protection flagged secret key inside branch commit diff", "git_ops"),
    ("inspect repository commit log graph after branch merge pull request", "git_ops"),
    ("حل علامات تعارض الدمج قبل رفع فرع الميزة الى المستودع", "git_ops"),
    ("فتح طلب سحب للفرع مع رسائل حفظ قياسية ومراجعة التغييرات في المستودع", "git_ops"),
    ("اخراج ملف الاسرار من تتبع الفرع والمستودع دون حذفه من الجهاز", "git_ops"),
    ("حماية الفرع الرئيسي في المستودع منعت الدفع المباشر دون مراجعة طلب السحب", "git_ops"),
    ("اضافة اوزان النماذج الى قائمة التجاهل قبل رفع تعديلات الفرع للمستودع", "git_ops"),
    ("تحديث الفرع المحلي فوق اخر تعديلات المستودع قبل دمج طلب السحب", "git_ops"),
    ("نظام فحص الاسرار في المستودع حجب رفع مفتاح داخل تعديلات الفرع", "git_ops"),
    ("مراجعة سجل تعديلات الفروع في المستودع بعد دمج طلب السحب بنجاح", "git_ops"),
    # --- ml_eval (16) ---
    ("prevent target leakage between model training and validation split", "ml_eval"),
    ("high model training accuracy but poor validation recall overfitting", "ml_eval"),
    ("compute macro precision recall and f1 validation metrics for classifier", "ml_eval"),
    ("inspect classifier confusion matrix to diagnose validation recall errors", "ml_eval"),
    ("monitor model validation metrics and data drift after deployment", "ml_eval"),
    ("build simple classifier baseline and validation split before complex model", "ml_eval"),
    ("stratified validation split keeps rare model classes balanced in metrics", "ml_eval"),
    ("evaluate classifier recall and calibration on holdout validation split", "ml_eval"),
    ("منع تسرب بيانات عينة الاختبار الى مرحلة تدريب وتقييم النموذج", "ml_eval"),
    ("دقة تدريب النموذج مرتفعة لكن تقييم عينة التحقق ضعيف بسبب فرط الملاءمة", "ml_eval"),
    ("حساب مقاييس تقييم النموذج للضبط والاستدعاء على عينة اختبار غير متوازنة", "ml_eval"),
    ("تحليل مصفوفة الالتباس في تقييم النموذج لكشف اخطاء الاستدعاء والاختبار", "ml_eval"),
    ("مراقبة انحراف توزيع البيانات ومقاييس تقييم النموذج بعد النشر", "ml_eval"),
    ("بناء خط اساس بسيط لقياس مقاييس تقييم النموذج على عينة الاختبار", "ml_eval"),
    ("التقسيم الطبقي يحفظ توازن فئات عينة الاختبار عند تقييم وتدريب النموذج", "ml_eval"),
    ("تقييم تعميم ومقاييس المصنف على عينة اختبار جديدة لم يرها النموذج", "ml_eval"),
)

STOP_WORDS: frozenset[str] = frozenset(
    {
        "to",
        "on",
        "in",
        "for",
        "and",
        "or",
        "a",
        "an",
        "the",
        "of",
        "with",
        "from",
        "after",
        "before",
        "during",
        "into",
        "but",
        "how",
        "when",
        "في",
        "من",
        "على",
        "الى",
        "عن",
        "مع",
        "قبل",
        "بعد",
        "عند",
        "بين",
        "ان",
        "او",
        "و",
        "تم",
        "لم",
        "لا",
        "كيف",
    }
)

_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0600-\u06FF]+")


def normalize_arabic(text: str) -> str:
    """Apply lightweight Arabic orthographic normalization for lexical matching."""
    cleaned = _DIACRITICS_RE.sub("", text)
    return (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def tokenize(text: str) -> list[str]:
    """Extract normalized Arabic and English tokens while filtering common stop words."""
    normalized = normalize_arabic(text.lower())
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Strip the Arabic definite article "ال" on longer nouns to reduce sparsity
        if tok.startswith("ال") and len(tok) > 4 and "\u0600" <= tok[0] <= "\u06FF":
            tok = tok[2:]
        if tok and tok not in STOP_WORDS:
            tokens.append(tok)
    return tokens


def compute_saudi_vat(subtotal_sar: str | float | Decimal, rate: Decimal = Decimal("0.15")) -> dict[str, Decimal]:
    """Deterministic business rule example: 15% Saudi VAT calculation (never use ML here)."""
    subtotal = Decimal(str(subtotal_sar))
    if subtotal < Decimal("0"):
        raise ValueError("subtotal_sar must be non-negative")
    vat = (subtotal * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total = (subtotal + vat).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"subtotal": subtotal.quantize(Decimal("0.01")), "vat": vat, "total": total}


def stratified_split(
    samples: Sequence[tuple[str, str]],
    *,
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split labeled samples preserving per-class proportions deterministically."""
    if not samples:
        raise ValueError("samples must not be empty")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError("test_ratio must be strictly between 0.0 and 1.0")

    by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for text, label in samples:
        by_label[label].append((text, label))

    rng = random.Random(seed)
    train: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []

    for label in sorted(by_label):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        n_test = max(1, round(len(bucket) * test_ratio))
        if n_test >= len(bucket):
            raise ValueError(f"Class {label!r} has too few samples ({len(bucket)}) for test_ratio={test_ratio}")
        test.extend(bucket[:n_test])
        train.extend(bucket[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def predict_rules(text: str) -> str:
    """Deliberately narrow keyword-rule baseline showing brittle coverage on paraphrases."""
    tokens = set(tokenize(text))
    if tokens & {"invoice", "vat", "refund", "فاتوره", "ضريبي", "استرداد"}:
        return "billing"
    if tokens & {"venv", "pip", "uv", "ubuntu", "virtualenv", "بايثون", "لينكس"}:
        return "environment"
    if tokens & {"git", "gitignore", "rebase", "github", "merge", "تجاهل", "سحب"}:
        return "git_ops"
    if tokens & {"overfitting", "leakage", "confusion", "drift", "التباس", "انحراف"}:
        return "ml_eval"
    return "unknown"


class TinyNaiveBayes:
    """Zero-dependency Multinomial Naive Bayes classifier with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if isinstance(alpha, bool) or alpha <= 0:
            raise ValueError("alpha smoothing parameter must be a positive number")
        self.alpha = float(alpha)
        self.class_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.class_token_totals: Counter[str] = Counter()
        self.vocab: set[str] = set()
        self._fitted = False

    def fit(self, samples: Sequence[tuple[str, str]]) -> TinyNaiveBayes:
        if not samples:
            raise ValueError("Cannot fit TinyNaiveBayes on an empty dataset")
        self.class_counts.clear()
        self.word_counts.clear()
        self.class_token_totals.clear()
        self.vocab.clear()

        for text, label in samples:
            self.class_counts[label] += 1
            for tok in tokenize(text):
                self.word_counts[label][tok] += 1
                self.class_token_totals[label] += 1
                self.vocab.add(tok)

        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted or not self.class_counts:
            raise RuntimeError("TinyNaiveBayes must be fitted before prediction")

    def oov_rate(self, text: str) -> float:
        """Return fraction of normalized tokens not present in the training vocabulary."""
        self._check_fitted()
        tokens = tokenize(text)
        if not tokens:
            return 1.0
        unseen = sum(1 for tok in tokens if tok not in self.vocab)
        return round(unseen / len(tokens), 4)

    def predict_proba(self, text: str) -> dict[str, float]:
        """Compute posterior class probabilities via log-space softmax."""
        self._check_fitted()
        total_docs = sum(self.class_counts.values())
        vocab_size = max(1, len(self.vocab))
        tokens = tokenize(text)

        log_scores: dict[str, float] = {}
        for label in sorted(self.class_counts):
            doc_count = self.class_counts[label]
            log_prob = math.log(doc_count / total_docs)
            denom = self.class_token_totals[label] + self.alpha * vocab_size
            for tok in tokens:
                count = self.word_counts[label][tok] + self.alpha
                log_prob += math.log(count / denom)
            log_scores[label] = log_prob

        max_log = max(log_scores.values())
        exp_scores = {lbl: math.exp(score - max_log) for lbl, score in log_scores.items()}
        norm = sum(exp_scores.values())
        return {lbl: val / norm for lbl, val in exp_scores.items()}

    def predict(self, text: str) -> str:
        """Predict the highest-posterior class label."""
        probs = self.predict_proba(text)
        return max(sorted(probs), key=lambda lbl: probs[lbl])


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    model_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    unknown_count: int
    misclassified: tuple[tuple[str, str, str], ...]


def evaluate_classifier(
    model_name: str,
    predict_fn: Callable[[str], str],
    dataset: Sequence[tuple[str, str]],
    *,
    labels: Sequence[str] = CLASSES,
) -> EvaluationReport:
    """Evaluate predictions with exact per-class Precision/Recall/F1 and confusion matrix."""
    if not dataset:
        raise ValueError("dataset must not be empty")

    label_list = list(labels)
    cm: dict[str, dict[str, int]] = {true_lbl: defaultdict(int) for true_lbl in label_list}
    correct = 0
    unknown_count = 0
    misclassified: list[tuple[str, str, str]] = []

    for text, true_label in dataset:
        pred = predict_fn(text)
        if true_label not in cm:
            cm[true_label] = defaultdict(int)
        cm[true_label][pred] += 1
        if pred == true_label:
            correct += 1
        else:
            misclassified.append((text, true_label, pred))
        if pred == "unknown":
            unknown_count += 1

    per_class: dict[str, ClassMetrics] = {}
    for lbl in label_list:
        tp = cm[lbl].get(lbl, 0)
        fp = sum(cm[other].get(lbl, 0) for other in cm if other != lbl)
        fn = sum(cnt for pred_lbl, cnt in cm[lbl].items() if pred_lbl != lbl)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[lbl] = ClassMetrics(
            label=lbl,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            support=support,
        )

    n_classes = len(label_list)
    macro_p = round(sum(m.precision for m in per_class.values()) / n_classes, 4)
    macro_r = round(sum(m.recall for m in per_class.values()) / n_classes, 4)
    macro_f1 = round(sum(m.f1 for m in per_class.values()) / n_classes, 4)
    accuracy = round(correct / len(dataset), 4)

    return EvaluationReport(
        model_name=model_name,
        accuracy=accuracy,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion_matrix={k: dict(v) for k, v in cm.items()},
        unknown_count=unknown_count,
        misclassified=tuple(misclassified),
    )


def format_report(report: EvaluationReport) -> str:
    """Format an EvaluationReport as a concise plain-text engineering table."""
    lines = [
        f"=== {report.model_name} ===",
        f"Accuracy: {report.accuracy:.1%} | Macro-P: {report.macro_precision:.3f} | "
        f"Macro-R: {report.macro_recall:.3f} | Macro-F1: {report.macro_f1:.3f} | "
        f"Unknowns: {report.unknown_count}",
        f"{'Class':<12} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Supp':>5}",
    ]
    for lbl, metrics in report.per_class.items():
        lines.append(
            f"{lbl:<12} {metrics.precision:>6.3f} {metrics.recall:>6.3f} {metrics.f1:>6.3f} {metrics.support:>5d}"
        )
    return "\n".join(lines)


def main() -> int:
    # 1. Where deterministic rules are strictly superior (0% tolerance for probabilistic errors)
    vat_result = compute_saudi_vat("1200.00")
    print(f"Deterministic Rule (Saudi VAT 15%): subtotal={vat_result['subtotal']} SAR -> total={vat_result['total']} SAR")

    # 2. Stratified split on 64 bilingual engineering & support tickets
    train_data, test_data = stratified_split(LABELED_TICKETS, test_ratio=0.25, seed=42)
    print(f"\nCorpus: {len(LABELED_TICKETS)} bilingual tickets -> train={len(train_data)}, test={len(test_data)}\n")

    rules_report = evaluate_classifier("Rule-Based Keyword Baseline", predict_rules, test_data)
    print(format_report(rules_report))

    nb = TinyNaiveBayes(alpha=1.0).fit(train_data)
    ml_report = evaluate_classifier("TinyNaiveBayes (Multinomial NB)", nb.predict, test_data)
    print("\n" + format_report(ml_report))

    # 3. Failure analysis: concrete tickets where brittle rules failed but TinyNaiveBayes succeeded
    rules_rescued = [
        (text, true_lbl)
        for text, true_lbl, pred_lbl in rules_report.misclassified
        if nb.predict(text) == true_lbl
    ]
    print(f"\nTickets rescued by TinyNaiveBayes over keyword rules ({len(rules_rescued)}):")
    for text, true_lbl in rules_rescued[:4]:
        probs = nb.predict_proba(text)
        print(f"  - [{true_lbl}] p={probs[true_lbl]:.2f} | rules='unknown' | {text}")

    # 4. Where classical bag-of-words ML hits its limit (out-of-vocabulary / novel intent -> escalate to LLM)
    unseen_ticket = "draft executive board memo comparing hybrid kubernetes gpu cluster pricing"
    oov = nb.oov_rate(unseen_ticket)
    probs = nb.predict_proba(unseen_ticket)
    print(
        f"\nOOV Escalation Probe: oov_rate={oov:.0%}, max_prob={max(probs.values()):.2f} -> "
        "route to LLM / human triage instead of trusting bag-of-words!"
    )

    assert len(LABELED_TICKETS) >= 60
    assert ml_report.macro_f1 > rules_report.macro_f1
    assert ml_report.accuracy >= 0.85
    assert oov >= 0.8
    print("\nModule 05 comparison verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
