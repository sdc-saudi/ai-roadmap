#!/usr/bin/env python3
"""Station 05 Example: Evaluation Metrics (Confusion Matrix, ROC-AUC, PR-AUC, MAE/RMSE) & Baselines."""

from __future__ import annotations

import math
import random
import statistics


def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def roc_auc_score(y_true: list[int], y_scores: list[float]) -> float:
    """Compute ROC-AUC via trapezoidal rule over descending probability thresholds."""
    pos_total = sum(y_true)
    neg_total = len(y_true) - pos_total
    if pos_total == 0 or neg_total == 0:
        return 0.5
    pairs = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_fpr, prev_tpr = 0.0, 0.0
    auc = 0.0
    i = 0
    while i < len(pairs):
        score = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == score:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr = tp / pos_total
        fpr = fp / neg_total
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_fpr, prev_tpr = fpr, tpr
    return round(auc, 4)


def pr_auc_score(y_true: list[int], y_scores: list[float]) -> float:
    """Compute Average Precision (PR-AUC) across ranked scores."""
    pos_total = sum(y_true)
    if pos_total == 0:
        return 0.0
    pairs = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    ap = 0.0
    for idx, (_, yt) in enumerate(pairs, start=1):
        if yt == 1:
            tp += 1
            ap += tp / idx
    return round(ap / pos_total, 4)


def classification_report(y_true: list[int], y_scores: list[float], threshold: float = 0.5) -> dict[str, float]:
    if not y_true or len(y_true) != len(y_scores):
        raise ValueError("y_true and y_scores must be non-empty and equal length.")
    preds = [1 if p >= threshold else 0 for p in y_scores]
    cm = confusion_matrix(y_true, preds)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": roc_auc_score(y_true, y_scores),
        "pr_auc": pr_auc_score(y_true, y_scores),
    }


def regression_report(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    n = len(y_true)
    mae = sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / n
    rmse = math.sqrt(sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n)
    mape = sum(abs(yt - yp) / max(1e-6, abs(yt)) for yt, yp in zip(y_true, y_pred)) / n
    mu = statistics.mean(y_true)
    ss_tot = sum((yt - mu) ** 2 for yt in y_true) or 1.0
    r2 = 1.0 - sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / ss_tot
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "mape": round(mape, 4), "r2": round(r2, 4)}


def main() -> int:
    rng = random.Random(42)
    # Skewed 10% positive classification scenario
    y_true = [1 if rng.random() < 0.10 else 0 for _ in range(400)]
    model_scores = [
        min(0.99, max(0.01, rng.gauss(0.76, 0.15) if yt == 1 else rng.gauss(0.22, 0.15)))
        for yt in y_true
    ]
    majority_prob = sum(y_true) / len(y_true)
    dummy_scores = [majority_prob] * len(y_true)

    dummy_m = classification_report(y_true, dummy_scores, threshold=0.5)
    model_m = classification_report(y_true, model_scores, threshold=0.5)

    # Regression baseline vs model
    y_reg = [100.0 + 20.0 * rng.gauss(0, 1) for _ in range(150)]
    dummy_reg = [statistics.mean(y_reg)] * len(y_reg)
    model_reg = [yt + rng.gauss(0, 4.0) for yt in y_reg]
    reg_dummy_m = regression_report(y_reg, dummy_reg)
    reg_model_m = regression_report(y_reg, model_reg)

    print("Imbalanced Classification (10% positive):")
    print("  Dummy Majority Baseline :", dummy_m)
    print("  Trained Classifier      :", model_m)
    print("\nRegression Evaluation:")
    print("  Mean Baseline :", reg_dummy_m)
    print("  Trained Model :", reg_model_m)

    assert dummy_m["accuracy"] >= 0.85 and dummy_m["f1"] == 0.0
    assert model_m["f1"] > 0.70 and model_m["roc_auc"] > 0.90
    assert reg_dummy_m["r2"] == 0.0 and reg_model_m["r2"] > 0.90
    print("\nAll metrics and baseline comparison checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
