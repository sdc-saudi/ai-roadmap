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
    """Compute Average Precision (PR-AUC) with exact tie grouping over unique score thresholds."""
    pos_total = sum(y_true)
    if pos_total == 0:
        return 0.0
    pairs = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(pairs):
        score = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == score:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        precision = tp / (tp + fp)
        recall = tp / pos_total
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return round(ap, 4)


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


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _fit_logistic(X: list[tuple[float, float]], y: list[int], steps: int = 400, lr: float = 0.25) -> tuple[float, float, float]:
    w0 = w1 = b = 0.0
    n = len(X)
    for _ in range(steps):
        g0 = g1 = gb = 0.0
        for (x0, x1), yt in zip(X, y):
            err = _sigmoid(w0 * x0 + w1 * x1 + b) - yt
            g0 += err * x0
            g1 += err * x1
            gb += err
        w0 -= lr * (g0 / n)
        w1 -= lr * (g1 / n)
        b -= lr * (gb / n)
    return w0, w1, b


def _fit_linear_1d(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    var_x = sum((x - mx) ** 2 for x in xs) or 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var_x
    intercept = my - slope * mx
    return slope, intercept


def main() -> int:
    rng = random.Random(42)
    # Skewed ~12% positive classification scenario with clean train/test split (no y_true peeking)
    X_all = [(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(800)]
    y_all = [
        1 if rng.random() < _sigmoid(-3.1 + 2.4 * x0 - 2.0 * x1) else 0
        for x0, x1 in X_all
    ]
    X_train, y_train = X_all[:400], y_all[:400]
    X_test, y_test = X_all[400:], y_all[400:]

    w0, w1, b = _fit_logistic(X_train, y_train)
    model_scores = [_sigmoid(w0 * x0 + w1 * x1 + b) for x0, x1 in X_test]
    majority_prob = sum(y_train) / len(y_train)
    dummy_scores = [majority_prob] * len(y_test)
    test_pos_rate = round(sum(y_test) / len(y_test), 4)

    dummy_m = classification_report(y_test, dummy_scores, threshold=0.5)
    model_m = classification_report(y_test, model_scores, threshold=0.5)

    # Regression baseline vs linear model fitted strictly on train split
    x_reg = [rng.gauss(0.0, 1.0) for _ in range(300)]
    y_reg_all = [100.0 + 19.5 * x + rng.gauss(0.0, 4.0) for x in x_reg]
    x_reg_tr, y_reg_tr = x_reg[:150], y_reg_all[:150]
    x_reg_te, y_reg_te = x_reg[150:], y_reg_all[150:]
    slope, intercept = _fit_linear_1d(x_reg_tr, y_reg_tr)
    dummy_reg = [statistics.mean(y_reg_tr)] * len(y_reg_te)
    model_reg = [slope * x + intercept for x in x_reg_te]
    reg_dummy_m = regression_report(y_reg_te, dummy_reg)
    reg_model_m = regression_report(y_reg_te, model_reg)

    print(f"Imbalanced Classification ({test_pos_rate:.1%} positive on test split):")
    print("  Dummy Majority Baseline :", dummy_m)
    print("  Trained Classifier      :", model_m)
    print("\nRegression Evaluation:")
    print("  Mean Baseline :", reg_dummy_m)
    print("  Trained Model :", reg_model_m)

    assert dummy_m["accuracy"] >= 0.80 and dummy_m["f1"] == 0.0
    assert dummy_m["pr_auc"] == test_pos_rate
    assert model_m["f1"] > 0.65 and model_m["roc_auc"] > 0.90 and model_m["pr_auc"] > test_pos_rate * 4
    assert reg_dummy_m["r2"] <= 0.05 and reg_model_m["r2"] > 0.90
    print("\nAll metrics and baseline comparison checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
