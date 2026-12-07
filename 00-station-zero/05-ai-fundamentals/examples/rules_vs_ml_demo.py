#!/usr/bin/env python3
"""Module 05 Example: Compare a rule-based baseline vs a simple word-frequency ML classifier."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

TRAIN_DATA: list[tuple[str, str]] = [
    ("how to activate python virtual environment venv", "setup"),
    ("pip install error package dependency on linux", "setup"),
    ("conda or venv setup on ubuntu laptop", "setup"),
    ("git merge conflict when pulling main branch", "git"),
    ("how to open pull request and commit changes", "git"),
    ("gitignore file for python repository", "git"),
    ("train linear regression and split dataset safely", "ml"),
    ("evaluate classification model accuracy baseline metrics", "ml"),
    ("prevent data leakage and overfitting in validation split", "ml"),
]

TEST_DATA: list[tuple[str, str]] = [
    ("venv activation command fails in terminal", "setup"),
    ("fix commit history before pushing branch", "git"),
    ("validation split and baseline metrics for classifier", "ml"),
    ("environment missing package dependency", "setup"),  # No exact keyword like "venv"/"pip"!
    ("prevent overfitting during model validation", "ml"),  # No exact "regression"/"accuracy" keyword!
]

STOP_WORDS = {"to", "on", "in", "for", "and", "or", "a", "the", "when", "with", "during"}


def tokenize(text: str) -> list[str]:
    return [
        tok.strip(".,!?()").lower()
        for tok in text.split()
        if tok.strip(".,!?()").lower() and tok.strip(".,!?()").lower() not in STOP_WORDS
    ]


def predict_rules(text: str) -> str:
    tokens = set(tokenize(text))
    if tokens & {"venv", "pip", "ubuntu", "conda", "linux"}:
        return "setup"
    if tokens & {"git", "branch", "commit", "pull", "merge", "gitignore"}:
        return "git"
    if tokens & {"regression", "accuracy", "leakage", "dataset", "machine"}:
        return "ml"
    return "unknown"


class TinyNaiveBayes:
    """Zero-dependency multinomial Naive Bayes classifier."""

    def __init__(self) -> None:
        self.class_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, samples: list[tuple[str, str]]) -> None:
        for text, label in samples:
            self.class_counts[label] += 1
            for tok in tokenize(text):
                self.word_counts[label][tok] += 1
                self.vocab.add(tok)

    def predict(self, text: str) -> str:
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        tokens = tokenize(text)
        best_label = ""
        best_log_prob = -math.inf

        for label, doc_count in self.class_counts.items():
            log_prob = math.log(doc_count / total_docs)
            total_words = sum(self.word_counts[label].values())
            for tok in tokens:
                # Laplace smoothing (+1) avoids zero probability for unseen tokens
                count = self.word_counts[label][tok] + 1
                log_prob += math.log(count / (total_words + vocab_size))
            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_label = label
        return best_label


def evaluate(name: str, predict_fn, dataset: list[tuple[str, str]]) -> float:
    correct = 0
    print(f"\n--- {name} ---")
    for text, true_label in dataset:
        pred = predict_fn(text)
        ok = pred == true_label
        correct += int(ok)
        mark = "OK" if ok else "MISS"
        print(f"  [{mark}] true={true_label:<5} pred={pred:<7} | {text}")
    acc = correct / len(dataset)
    print(f"Accuracy: {correct}/{len(dataset)} ({acc:.0%})")
    return acc


def main() -> int:
    rules_acc = evaluate("Rule-Based Baseline", predict_rules, TEST_DATA)

    nb = TinyNaiveBayes()
    nb.fit(TRAIN_DATA)
    ml_acc = evaluate("Tiny ML Classifier (Naive Bayes)", nb.predict, TEST_DATA)

    assert ml_acc >= rules_acc, "ML baseline should match or beat brittle keyword rules here"
    assert ml_acc >= 0.8
    print("\nComparison finished: notice how rules return 'unknown' on unseen phrasing!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
