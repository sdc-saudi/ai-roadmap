#!/usr/bin/env python3
"""Station 01 Lab: ML Problem Framing, Pydantic v2 Prediction-Point Contract, and Leaky-Feature Collapse."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_FEATURES: tuple[str, ...] = (
    "tenure_months",
    "monthly_spend_sar",
    "support_tickets_30d",
    "login_days_30d",
    "failed_payments_90d",
    "plan_tier_score",
)
POST_OUTCOME_FEATURES: tuple[str, ...] = (
    "retention_coupon_issued",
    "post_churn_collection_calls",
)
TARGET_COL = "churned_30d"


class BusinessCostModel(BaseModel):
    """Maps confusion-matrix outcomes to net business value (SAR per customer)."""

    model_config = ConfigDict(frozen=True)

    tp_value_sar: float = Field(gt=0.0, description="Net value saved when intervening on a true churner.")
    fp_cost_sar: float = Field(le=0.0, description="Cost of unnecessary intervention on a non-churner (<= 0).")
    fn_cost_sar: float = Field(le=0.0, description="Lost revenue from missing a true churner (<= 0).")
    tn_value_sar: float = Field(default=0.0, description="Net value of correctly ignoring a loyal customer.")

    def optimal_probability_threshold(self) -> float:
        """Bayes-optimal probability threshold tau* maximizing expected net business value.

        Intervene iff p * tp_value + (1 - p) * fp_cost >= p * fn_cost + (1 - p) * tn_value.
        """
        numerator = self.tn_value_sar - self.fp_cost_sar
        denominator = (self.tp_value_sar - self.fn_cost_sar) + numerator
        return float(np.clip(numerator / denominator, 0.0, 1.0))

    def expected_net_value_per_sample(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute average net business value per customer (SAR)."""
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        total = (
            tp * self.tp_value_sar
            + fp * self.fp_cost_sar
            + fn * self.fn_cost_sar
            + tn * self.tn_value_sar
        )
        return float(total / max(len(yt), 1))


class FeatureAvailability(BaseModel):
    """Metadata certifying whether a feature exists at or before prediction time (t <= 0)."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    available_at_prediction_point: bool
    minutes_relative_to_prediction: int = Field(
        description="<= 0 means available at/before prediction; > 0 means post-outcome future feature."
    )

    @model_validator(mode="after")
    def _validate_consistency(self) -> FeatureAvailability:
        if self.available_at_prediction_point and self.minutes_relative_to_prediction > 0:
            raise ValueError(
                f"Feature '{self.name}' cannot be available_at_prediction_point=True "
                f"with positive minutes_relative_to_prediction={self.minutes_relative_to_prediction}."
            )
        return self


class PredictionPointContract(BaseModel):
    """Boundary contract separating pre-prediction features from post-outcome leakage columns."""

    model_config = ConfigDict(frozen=True)

    prediction_point: str = Field(min_length=1)
    label_horizon_days: int = Field(gt=0)
    feature_registry: tuple[FeatureAvailability, ...] = Field(min_length=1)

    def audit_features(self, candidate_features: Sequence[str]) -> list[str]:
        """Return all prediction-point leakage or unregistered feature violations."""
        registry_map = {f.name: f for f in self.feature_registry}
        issues: list[str] = []
        if not candidate_features:
            issues.append("candidate_features must not be empty.")
            return issues
        for feat in candidate_features:
            meta = registry_map.get(feat)
            if meta is None:
                issues.append(f"Unregistered feature outside contract: '{feat}'.")
            elif not meta.available_at_prediction_point or meta.minutes_relative_to_prediction > 0:
                issues.append(
                    f"Post-outcome leakage feature '{feat}' "
                    f"(t=+{meta.minutes_relative_to_prediction} min after '{self.prediction_point}')."
                )
        return issues


class ProblemSpec(BaseModel):
    """Strict Pydantic v2 ML Problem Specification binding business KPI, metric, baseline, and contract."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    task_type: Literal["binary_classification", "regression", "ranking"]
    target_name: str = Field(min_length=1)
    business_kpi: str = Field(min_length=1)
    offline_primary_metric: str = Field(min_length=1)
    baseline_strategy: str = Field(min_length=1)
    cost_model: BusinessCostModel
    contract: PredictionPointContract
    candidate_features: tuple[str, ...] = Field(min_length=1)
    enforce_contract: bool = Field(
        default=True,
        description="When True, Pydantic rejects any post-outcome or unregistered feature at construction time.",
    )

    @model_validator(mode="after")
    def _enforce_prediction_point_boundary(self) -> ProblemSpec:
        if self.enforce_contract:
            violations = self.contract.audit_features(self.candidate_features)
            if violations:
                raise ValueError("PredictionPointContract violation(s): " + " | ".join(violations))
        return self


def build_default_contract() -> PredictionPointContract:
    """Create the canonical SaaS subscription churn prediction-point contract."""
    registry = (
        FeatureAvailability(name="tenure_months", available_at_prediction_point=True, minutes_relative_to_prediction=0),
        FeatureAvailability(name="monthly_spend_sar", available_at_prediction_point=True, minutes_relative_to_prediction=0),
        FeatureAvailability(name="support_tickets_30d", available_at_prediction_point=True, minutes_relative_to_prediction=-60),
        FeatureAvailability(name="login_days_30d", available_at_prediction_point=True, minutes_relative_to_prediction=-60),
        FeatureAvailability(name="failed_payments_90d", available_at_prediction_point=True, minutes_relative_to_prediction=-15),
        FeatureAvailability(name="plan_tier_score", available_at_prediction_point=True, minutes_relative_to_prediction=0),
        FeatureAvailability(
            name="retention_coupon_issued",
            available_at_prediction_point=False,
            minutes_relative_to_prediction=7200,
        ),
        FeatureAvailability(
            name="post_churn_collection_calls",
            available_at_prediction_point=False,
            minutes_relative_to_prediction=14400,
        ),
    )
    return PredictionPointContract(
        prediction_point="at_day_0_renewal_window_open",
        label_horizon_days=30,
        feature_registry=registry,
    )


def build_default_cost_model() -> BusinessCostModel:
    """Create a realistic subscription retention cost model (SAR per customer)."""
    return BusinessCostModel(
        tp_value_sar=220.0,
        fp_cost_sar=-40.0,
        fn_cost_sar=-120.0,
        tn_value_sar=0.0,
    )


def generate_churn_dataset(n_samples: int = 840, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic tabular subscription-churn dataset with clean and post-outcome leaky columns."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.gamma(shape=2.4, scale=7.5, size=n_samples).clip(1.0, 60.0)
    monthly_spend_sar = rng.lognormal(mean=5.3, sigma=0.55, size=n_samples).clip(45.0, 2400.0)
    support_tickets_30d = rng.poisson(lam=1.6, size=n_samples).astype(float)
    login_days_30d = rng.binomial(n=30, p=0.48, size=n_samples).astype(float)
    failed_payments_90d = rng.poisson(lam=0.45, size=n_samples).astype(float)
    plan_tier_score = rng.choice([1.0, 2.0, 3.0], size=n_samples, p=[0.45, 0.35, 0.20])

    # True latent churn log-odds depend strictly on pre-prediction behavioral signals + realistic noise
    logit = (
        1.05
        - 0.095 * tenure_months
        + 0.78 * support_tickets_30d
        - 0.16 * login_days_30d
        + 1.45 * failed_payments_90d
        - 0.55 * plan_tier_score
        + 0.0008 * monthly_spend_sar
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_samples) < prob).astype(int)

    # Post-outcome leaky columns recorded in the warehouse ONLY AFTER cancellation/delinquency starts.
    # For non-churners with high support tickets / failed payments (who resolved issues before churning),
    # proactive outreach produces small non-zero values, causing the leaky classifier to suppress/invert
    # clean behavioral weights when post-outcome columns vanish in production!
    retention_coupon_issued = np.where(
        y == 1,
        (rng.random(n_samples) < 0.88).astype(float),
        (rng.random(n_samples) < 0.04).astype(float),
    )
    post_churn_collection_calls = np.where(
        y == 1,
        rng.poisson(lam=4.2, size=n_samples).astype(float) + 1.0,
        np.where(
            (support_tickets_30d >= 2.0) | (failed_payments_90d >= 1.0),
            rng.poisson(lam=0.35, size=n_samples).astype(float),
            0.0,
        ),
    )

    return pd.DataFrame(
        {
            "tenure_months": np.round(tenure_months, 2),
            "monthly_spend_sar": np.round(monthly_spend_sar, 2),
            "support_tickets_30d": support_tickets_30d,
            "login_days_30d": login_days_30d,
            "failed_payments_90d": failed_payments_90d,
            "plan_tier_score": plan_tier_score,
            "retention_coupon_issued": retention_coupon_issued,
            "post_churn_collection_calls": post_churn_collection_calls,
            TARGET_COL: y,
        }
    )


def _evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_model: BusinessCostModel,
    threshold: float,
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    clipped_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, clipped_prob, labels=[0, 1])),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "expected_net_value_sar": float(cost_model.expected_net_value_per_sample(y_true, y_pred)),
    }


def run_framing_benchmark(
    df: pd.DataFrame | None = None,
    cost_model: BusinessCostModel | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark DummyClassifier vs Clean Pipeline vs Leaky Pipeline (Validation vs Production Collapse)."""
    data = df if df is not None else generate_churn_dataset(n_samples=840, seed=seed)
    costs = cost_model if cost_model is not None else build_default_cost_model()
    threshold = costs.optimal_probability_threshold()

    all_features = list(CLEAN_FEATURES) + list(POST_OUTCOME_FEATURES)
    train_df, val_df = train_test_split(
        data,
        test_size=0.28,
        stratify=data[TARGET_COL],
        random_state=seed,
    )
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)

    # 1. Baseline: DummyClassifier(strategy="most_frequent")
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df[list(CLEAN_FEATURES)], y_train)
    dummy_prob = dummy.predict_proba(val_df[list(CLEAN_FEATURES)])[:, 1]
    dummy_metrics = _evaluate_predictions(y_val, dummy_prob, costs, threshold)

    # 2. Clean Pipeline: StandardScaler + LogisticRegression trained ONLY on pre-prediction features
    clean_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    clean_pipe.fit(train_df[list(CLEAN_FEATURES)], y_train)
    clean_prob = clean_pipe.predict_proba(val_df[list(CLEAN_FEATURES)])[:, 1]
    clean_val_metrics = _evaluate_predictions(y_val, clean_prob, costs, threshold)
    # In production, clean features exist identically at prediction time
    clean_prod_metrics = dict(clean_val_metrics)

    # 3. Leaky Pipeline: trained on clean + post-outcome features
    leaky_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    leaky_pipe.fit(train_df[all_features], y_train)
    leaky_val_prob = leaky_pipe.predict_proba(val_df[all_features])[:, 1]
    leaky_val_metrics = _evaluate_predictions(y_val, leaky_val_prob, costs, threshold)

    # Production serving simulation: post-outcome columns do not exist yet at prediction time (0.0)
    prod_df = val_df[all_features].copy()
    for col in POST_OUTCOME_FEATURES:
        prod_df[col] = 0.0
    leaky_prod_prob = leaky_pipe.predict_proba(prod_df)[:, 1]
    leaky_prod_metrics = _evaluate_predictions(y_val, leaky_prod_prob, costs, threshold)

    # Extract standardized coefficients of leaky pipeline to prove weight hijacking
    leaky_coefs = dict(
        zip(
            all_features,
            [round(float(w), 4) for w in leaky_pipe.named_steps["clf"].coef_[0]],
            strict=True,
        )
    )
    clean_coefs = dict(
        zip(
            CLEAN_FEATURES,
            [round(float(w), 4) for w in clean_pipe.named_steps["clf"].coef_[0]],
            strict=True,
        )
    )

    return {
        "n_rows": len(data),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "positive_rate": float(y_val.mean()),
        "optimal_threshold": threshold,
        "dummy": dummy_metrics,
        "clean_val": clean_val_metrics,
        "clean_prod": clean_prod_metrics,
        "leaky_val": leaky_val_metrics,
        "leaky_prod": leaky_prod_metrics,
        "clean_coefs": clean_coefs,
        "leaky_coefs": leaky_coefs,
        "val_probs": {
            "y_val": y_val,
            "clean_prob": clean_prob,
            "leaky_val_prob": leaky_val_prob,
            "leaky_prod_prob": leaky_prod_prob,
        },
    }


def build_framing_diagnostic_figure(
    results: dict[str, Any],
    dpi: int = 110,
) -> tuple[Any, tuple[Any, Any]]:
    """Build a 2-panel diagnostic figure exposing leaky PR-AUC collapse and business KPI impact."""
    import matplotlib.pyplot as plt

    fig, (ax_pr, ax_val) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=dpi)

    # Panel 1: PR-AUC across Validation vs Production Serving
    labels = ["Dummy\n(Most Frequent)", "Clean Pipeline\n(Pre-Prediction)", "Leaky Pipeline\n(+Post-Outcome)"]
    val_scores = [
        results["dummy"]["pr_auc"],
        results["clean_val"]["pr_auc"],
        results["leaky_val"]["pr_auc"],
    ]
    prod_scores = [
        results["dummy"]["pr_auc"],
        results["clean_prod"]["pr_auc"],
        results["leaky_prod"]["pr_auc"],
    ]

    x = np.arange(len(labels))
    width = 0.34
    bars_val = ax_pr.bar(x - width / 2, val_scores, width, label="Validation (Historical Dump)", color="#2563eb", alpha=0.88)
    bars_prod = ax_pr.bar(x + width / 2, prod_scores, width, label="Production (Post-Outcome Absent)", color="#dc2626", alpha=0.88)

    ax_pr.axhline(results["positive_rate"], color="#64748b", linestyle="--", linewidth=1.2, label=f"Base Rate ({results['positive_rate']:.2f})")
    ax_pr.set_xticks(x)
    ax_pr.set_xticklabels(labels, fontsize=9.5)
    ax_pr.set_ylim(0.0, 1.12)
    ax_pr.set_ylabel("PR-AUC (Average Precision)")
    ax_pr.set_title("Validation vs. Production PR-AUC Collapse", fontweight="bold")
    ax_pr.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)

    for bar in list(bars_val) + list(bars_prod):
        h = bar.get_height()
        ax_pr.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Annotate the collapse arrow on Leaky Pipeline
    ax_pr.annotate(
        f"Collapse: -{results['leaky_val']['pr_auc'] - results['leaky_prod']['pr_auc']:.2f}",
        xy=(2 + width / 2, prod_scores[2] + 0.05),
        xytext=(1.55, 0.90),
        arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.4},
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
    )

    # Panel 2: Expected Net Business Value (SAR per 1,000 customers)
    biz_labels = ["Dummy\n(No Action)", "Clean Pipeline\n(Production)", "Leaky Pipeline\n(Val Illusion)", "Leaky Pipeline\n(Production)"]
    biz_values = [
        results["dummy"]["expected_net_value_sar"] * 1000.0,
        results["clean_prod"]["expected_net_value_sar"] * 1000.0,
        results["leaky_val"]["expected_net_value_sar"] * 1000.0,
        results["leaky_prod"]["expected_net_value_sar"] * 1000.0,
    ]
    colors = ["#64748b", "#16a34a", "#f59e0b", "#dc2626"]
    xb = np.arange(len(biz_labels))
    bars_biz = ax_val.bar(xb, biz_values, width=0.55, color=colors, alpha=0.90)
    ax_val.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax_val.set_xticks(xb)
    ax_val.set_xticklabels(biz_labels, fontsize=9.0)
    ax_val.set_ylabel("Expected Net Value (SAR / 1,000 Customers)")
    ax_val.set_title(f"Business KPI at Bayes Threshold tau*={results['optimal_threshold']:.2f}", fontweight="bold")
    ax_val.spines["top"].set_visible(False)
    ax_val.spines["right"].set_visible(False)

    y_min = min(biz_values) * 1.25 if min(biz_values) < 0 else -5000.0
    y_max = max(biz_values) * 1.22 if max(biz_values) > 0 else 5000.0
    ax_val.set_ylim(y_min, y_max)
    for bar, val in zip(bars_biz, biz_values, strict=True):
        offset = (y_max - y_min) * 0.025
        va = "bottom" if val >= 0 else "top"
        y_pos = val + offset if val >= 0 else val - offset
        ax_val.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{val:+,.0f}", ha="center", va=va, fontsize=8.5)

    fig.tight_layout()
    return fig, (ax_pr, ax_val)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 01: ML Problem Framing & Leaky Feature Collapse Lab.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported figure.")
    args = parser.parse_args(argv)

    contract = build_default_contract()
    cost_model = build_default_cost_model()

    # 1. Demonstrate Pydantic v2 contract enforcement
    clean_spec = ProblemSpec(
        name="Subscription 30d Churn Risk (Clean)",
        task_type="binary_classification",
        target_name=TARGET_COL,
        business_kpi="Expected Net Retention Value (SAR / 1,000 accounts)",
        offline_primary_metric="PR-AUC & Log-Loss",
        baseline_strategy="DummyClassifier(most_frequent)",
        cost_model=cost_model,
        contract=contract,
        candidate_features=CLEAN_FEATURES,
        enforce_contract=True,
    )
    leaky_audit_spec = ProblemSpec(
        name="Subscription 30d Churn Risk (Leaky Audit)",
        task_type="binary_classification",
        target_name=TARGET_COL,
        business_kpi="Expected Net Retention Value (SAR / 1,000 accounts)",
        offline_primary_metric="PR-AUC & Log-Loss",
        baseline_strategy="DummyClassifier(most_frequent)",
        cost_model=cost_model,
        contract=contract,
        candidate_features=CLEAN_FEATURES + POST_OUTCOME_FEATURES,
        enforce_contract=False,
    )
    violations = leaky_audit_spec.contract.audit_features(leaky_audit_spec.candidate_features)

    print(f"Clean ProblemSpec validated : {clean_spec.name} (tau*={cost_model.optimal_probability_threshold():.4f})")
    print(f"Leaky Spec Contract Audit   : {len(violations)} violation(s) -> {violations}")

    # 2. Run real scikit-learn benchmark
    results = run_framing_benchmark(cost_model=cost_model, seed=args.seed)
    print(f"\nDataset: {results['n_rows']} rows (positive rate={results['positive_rate']:.2%})")
    print(f"{'Model / Regime':<30} | {'PR-AUC':>7} | {'LogLoss':>8} | {'F1':>6} | {'Net SAR/1k':>11}")
    print("-" * 74)
    for label, key in (
        ("Dummy (Most Frequent)", "dummy"),
        ("Clean Pipeline (Val/Prod)", "clean_prod"),
        ("Leaky Pipeline (Val Dump)", "leaky_val"),
        ("Leaky Pipeline (Production)", "leaky_prod"),
    ):
        m = results[key]
        print(
            f"{label:<30} | {m['pr_auc']:>7.4f} | {m['log_loss']:>8.4f} | "
            f"{m['f1']:>6.4f} | {m['expected_net_value_sar'] * 1000:>+11,.1f}"
        )

    if args.out is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, _axes = build_framing_diagnostic_figure(results, dpi=args.dpi)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
