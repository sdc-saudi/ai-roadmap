#!/usr/bin/env python3
"""Station 01 Example: ML Problem Framing, Prediction-Point Guard, and Heuristic Baseline."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    task_type: str  # "binary_classification" | "regression" | "ranking"
    target_name: str
    prediction_point: str
    label_horizon_days: int
    primary_metric: str
    baseline_name: str
    candidate_features: tuple[str, ...]
    post_outcome_columns: tuple[str, ...] = field(default_factory=tuple)


def validate_problem_spec(spec: ProblemSpec) -> list[str]:
    """Validate ML framing discipline before writing training code."""
    issues: list[str] = []
    if spec.task_type not in {"binary_classification", "regression", "ranking"}:
        issues.append(f"Unsupported task_type: {spec.task_type}")
    if spec.label_horizon_days <= 0:
        issues.append("label_horizon_days must be positive.")
    if not spec.primary_metric.strip():
        issues.append("primary_metric is required.")
    if not spec.baseline_name.strip():
        issues.append("baseline_name must be defined before modeling.")
    leaked = set(spec.candidate_features) & set(spec.post_outcome_columns)
    if leaked:
        issues.append(f"Post-outcome leakage features present: {sorted(leaked)}")
    return issues


def generate_delivery_orders(n: int = 300, seed: int = 42) -> list[dict[str, float]]:
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []
    for _ in range(n):
        distance_km = rng.uniform(1.0, 28.0)
        peak_hour = 1.0 if rng.random() < 0.35 else 0.0
        courier_load = rng.randint(1, 7)
        prep_mins = rng.uniform(5.0, 35.0)
        logit = -3.4 + 0.12 * distance_km + 1.1 * peak_hour + 0.32 * courier_load + 0.05 * prep_mins
        prob = 1.0 / (1.0 + math.exp(-logit))
        delayed = 1.0 if rng.random() < prob else 0.0
        rows.append(
            {
                "distance_km": distance_km,
                "peak_hour": peak_hour,
                "courier_load": float(courier_load),
                "prep_mins": prep_mins,
                "delayed": delayed,
            }
        )
    return rows


def f1_score_binary(y_true: list[int], y_pred: list[int]) -> tuple[float, float, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def heuristic_baseline_predict(rows: list[dict[str, float]]) -> list[int]:
    """Simple non-ML business rule: flag peak hours with long distance."""
    return [1 if (r["distance_km"] > 16.0 and r["peak_hour"] == 1.0) else 0 for r in rows]


def linear_score_predict(rows: list[dict[str, float]]) -> list[int]:
    """Lightweight weighted scoring model fitted to problem drivers."""
    preds: list[int] = []
    for r in rows:
        score = (
            -3.3
            + 0.12 * r["distance_km"]
            + 1.05 * r["peak_hour"]
            + 0.30 * r["courier_load"]
            + 0.05 * r["prep_mins"]
        )
        preds.append(1 if score >= 0.0 else 0)
    return preds


def main() -> int:
    bad_spec = ProblemSpec(
        name="Delivery SLA Risk (Leaky)",
        task_type="binary_classification",
        target_name="is_delayed_over_45m",
        prediction_point="at_order_dispatch",
        label_horizon_days=1,
        primary_metric="F1",
        baseline_name="Distance+Peak Rule",
        candidate_features=("distance_km", "peak_hour", "actual_arrival_mins"),
        post_outcome_columns=("actual_arrival_mins", "customer_refund_issued"),
    )
    good_spec = ProblemSpec(
        name="Delivery SLA Risk (Clean)",
        task_type="binary_classification",
        target_name="is_delayed_over_45m",
        prediction_point="at_order_dispatch",
        label_horizon_days=1,
        primary_metric="F1",
        baseline_name="Distance+Peak Rule",
        candidate_features=("distance_km", "peak_hour", "courier_load", "prep_mins"),
        post_outcome_columns=("actual_arrival_mins", "customer_refund_issued"),
    )

    bad_issues = validate_problem_spec(bad_spec)
    good_issues = validate_problem_spec(good_spec)
    print("Bad Spec Check :", bad_issues)
    print("Good Spec Check:", good_issues)

    orders = generate_delivery_orders(n=400, seed=42)
    y_true = [int(r["delayed"]) for r in orders]
    base_metrics = f1_score_binary(y_true, heuristic_baseline_predict(orders))
    model_metrics = f1_score_binary(y_true, linear_score_predict(orders))

    print(f"Positive Rate : {sum(y_true)/len(y_true):.2%}")
    print(f"Heuristic Rule (P, R, F1): {base_metrics}")
    print(f"ML Scorer      (P, R, F1): {model_metrics}")

    assert len(bad_issues) == 1 and "actual_arrival_mins" in bad_issues[0]
    assert good_issues == []
    assert model_metrics[2] > base_metrics[2]
    print("All problem framing and baseline checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
