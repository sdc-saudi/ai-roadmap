"""Proof-of-Build Checkpoint tests for Station Zero / Module 05 (AI Fundamentals)."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

import pytest


def test_bilingual_corpus_size_balance_and_stratified_split(ai_mod: Any) -> None:
    corpus = ai_mod.LABELED_TICKETS
    assert len(corpus) >= 60

    counts = Counter(label for _, label in corpus)
    assert set(counts.keys()) == set(ai_mod.CLASSES)
    assert len(set(counts.values())) == 1  # balanced classes

    has_arabic = sum(1 for text, _ in corpus if any("\u0600" <= ch <= "\u06FF" for ch in text))
    has_english = sum(1 for text, _ in corpus if any("a" <= ch.lower() <= "z" for ch in text))
    assert has_arabic >= 24
    assert has_english >= 24

    train_a, test_a = ai_mod.stratified_split(corpus, test_ratio=0.25, seed=42)
    train_b, test_b = ai_mod.stratified_split(corpus, test_ratio=0.25, seed=42)
    assert train_a == train_b and test_a == test_b
    assert len(train_a) + len(test_a) == len(corpus)
    assert set(train_a).isdisjoint(set(test_a))

    test_counts = Counter(label for _, label in test_a)
    assert all(cnt == 4 for cnt in test_counts.values())


def test_deterministic_vat_rule_exact_arithmetic(ai_mod: Any) -> None:
    res = ai_mod.compute_saudi_vat("1000.00")
    assert res["subtotal"] == Decimal("1000.00")
    assert res["vat"] == Decimal("150.00")
    assert res["total"] == Decimal("1150.00")

    with pytest.raises(ValueError, match="non-negative"):
        ai_mod.compute_saudi_vat("-10.00")


def test_tiny_naive_bayes_beats_rules_on_stratified_test_split(ai_mod: Any) -> None:
    train_data, test_data = ai_mod.stratified_split(ai_mod.LABELED_TICKETS, test_ratio=0.25, seed=42)

    rules_report = ai_mod.evaluate_classifier("Rules", ai_mod.predict_rules, test_data)
    clf = ai_mod.TinyNaiveBayes(alpha=1.0).fit(train_data)
    ml_report = ai_mod.evaluate_classifier("TinyNaiveBayes", clf.predict, test_data)

    assert rules_report.unknown_count >= 3
    assert ml_report.unknown_count == 0
    assert ml_report.macro_f1 > rules_report.macro_f1
    assert ml_report.accuracy > rules_report.accuracy
    assert ml_report.accuracy >= 0.85

    cm_total = sum(sum(row.values()) for row in ml_report.confusion_matrix.values())
    assert cm_total == len(test_data)


def test_tiny_naive_bayes_probabilities_oov_and_validation(ai_mod: Any) -> None:
    with pytest.raises(ValueError, match="alpha"):
        ai_mod.TinyNaiveBayes(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        ai_mod.TinyNaiveBayes(alpha=True)

    unfitted = ai_mod.TinyNaiveBayes()
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.predict("invoice copy")

    train_data, _ = ai_mod.stratified_split(ai_mod.LABELED_TICKETS, test_ratio=0.25, seed=42)
    clf = ai_mod.TinyNaiveBayes(alpha=1.0).fit(train_data)

    probs = clf.predict_proba("طلب نسخة من الفاتورة الضريبية للاشتراك")
    assert set(probs.keys()) == set(ai_mod.CLASSES)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert clf.predict("طلب نسخة من الفاتورة الضريبية للاشتراك") == "billing"

    oov = clf.oov_rate("quantum entanglement telescope nebula orbit")
    assert oov == 1.0


def test_evaluate_classifier_precision_recall_f1_exact_math(ai_mod: Any) -> None:
    # Deterministic synthetic predictions to verify exact P/R/F1 formulas
    synthetic = [
        ("t1", "billing"),
        ("t2", "billing"),
        ("t3", "git_ops"),
        ("t4", "git_ops"),
    ]
    preds = {"t1": "billing", "t2": "git_ops", "t3": "git_ops", "t4": "unknown"}
    report = ai_mod.evaluate_classifier("Synthetic", lambda x: preds[x], synthetic, labels=("billing", "git_ops"))

    # billing: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3
    assert report.per_class["billing"].precision == 1.0
    assert report.per_class["billing"].recall == 0.5
    assert abs(report.per_class["billing"].f1 - 0.6667) < 1e-4

    # git_ops: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    assert report.per_class["git_ops"].precision == 0.5
    assert report.per_class["git_ops"].recall == 0.5
    assert report.per_class["git_ops"].f1 == 0.5
    assert report.unknown_count == 1
    assert report.accuracy == 0.5
