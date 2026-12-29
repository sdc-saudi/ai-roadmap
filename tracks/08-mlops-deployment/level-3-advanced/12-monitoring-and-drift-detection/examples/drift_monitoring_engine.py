#!/usr/bin/env python3
"""Station 12: Multi-Signal Production Drift Monitoring Engine (Track 08 Canonical Drift Owner).

Provides tie-safe statistical drift tests, embedding centroid shift diagnostics, delayed-label
concept drift vs harmless covariate noise separation, consecutive-window alert suppression, and
isolated `prometheus_client.CollectorRegistry` metric exposition:
  - 10-quantile PSI with reference bin edges & epsilon floor
  - Tie-safe `scipy.stats.ks_2samp`
  - Bounded `scipy.spatial.distance.jensenshannon` & `scipy.stats.wasserstein_distance`
  - Categorical `scipy.stats.chi2_contingency` (with unseen-category tracking)
  - Prediction-score & embedding cosine-centroid shift
  - Delayed ground-truth concept drift vs harmless non-causal covariate noise classifier
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance


class DriftThresholds(BaseModel):
    """Operational thresholds for multi-signal drift alerting."""

    model_config = ConfigDict(extra="forbid")

    min_sample_size: int = 50
    psi_warn: float = 0.10
    psi_crit: float = 0.25
    ks_alpha: float = 0.01
    js_warn: float = 0.15
    js_crit: float = 0.30
    chi2_alpha: float = 0.01
    embedding_cosine_warn: float = 0.08
    embedding_cosine_crit: float = 0.20
    max_f1_drop: float = 0.05


class NumericFeatureDriftReport(BaseModel):
    """Statistical drift diagnostics for a continuous numeric feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    is_causal: bool
    psi: float
    ks_stat: float
    ks_pvalue: float
    js_distance: float
    wasserstein: float
    status: str  # OK | WARNING | CRITICAL


class CategoricalFeatureDriftReport(BaseModel):
    """Chi-squared & distribution shift report for a categorical feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    is_causal: bool
    chi2_stat: float
    p_value: float
    dof: int
    total_variation_distance: float
    unseen_categories: list[str]
    status: str  # OK | WARNING | CRITICAL


class EmbeddingDriftReport(BaseModel):
    """Centroid cosine distance and L2 shift report for vector embeddings."""

    model_config = ConfigDict(extra="forbid")

    cosine_centroid_shift: float
    l2_centroid_shift: float
    status: str  # OK | WARNING | CRITICAL


class PredictionDriftReport(BaseModel):
    """Model output probability shift diagnostics."""

    model_config = ConfigDict(extra="forbid")

    psi: float
    ks_stat: float
    ks_pvalue: float
    wasserstein: float
    ref_positive_rate: float
    prod_positive_rate: float
    positive_rate_delta: float
    status: str  # OK | WARNING | CRITICAL


class DelayedLabelConceptReport(BaseModel):
    """Delayed ground-truth performance comparison for concept drift attribution."""

    model_config = ConfigDict(extra="forbid")

    labels_available: bool
    ref_f1: float | None = None
    delayed_f1: float | None = None
    f1_drop: float | None = None
    concept_drift_confirmed: bool = False


class DriftEvaluationReport(BaseModel):
    """Full structured drift monitoring report and incident diagnosis."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    model_version: str
    sample_size: int
    severity: str  # HEALTHY | INSUFFICIENT_DATA | WARNING | CRITICAL
    diagnosis: str  # HEALTHY | INSUFFICIENT_DATA | HARMLESS_COVARIATE_NOISE | PROXY_DRIFT_PENDING_LABELS | CONCEPT_DRIFT_CONFIRMED
    recommended_action: str
    causal_breached_features: list[str] = Field(default_factory=list)
    non_causal_shifted_features: list[str] = Field(default_factory=list)
    numeric_features: dict[str, NumericFeatureDriftReport] = Field(default_factory=dict)
    categorical_features: dict[str, CategoricalFeatureDriftReport] = Field(default_factory=dict)
    prediction_drift: PredictionDriftReport | None = None
    embedding_drift: EmbeddingDriftReport | None = None
    concept_report: DelayedLabelConceptReport | None = None


def _bin_proportions(
    reference: np.ndarray, production: np.ndarray, n_bins: int = 10, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reference-quantile bin proportions safely even under heavy ties or constant arrays."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(reference, quantiles)
    unique_inner = np.unique(raw_edges[1:-1])
    edges = np.concatenate(([-np.inf], unique_inner, [np.inf]))

    ref_counts, _ = np.histogram(reference, bins=edges)
    prod_counts, _ = np.histogram(production, bins=edges)

    ref_p = np.maximum(ref_counts.astype(float) / float(len(reference)), eps)
    prod_p = np.maximum(prod_counts.astype(float) / float(len(production)), eps)
    ref_p = ref_p / ref_p.sum()
    prod_p = prod_p / prod_p.sum()
    return ref_p, prod_p


def compute_psi(
    reference: np.ndarray | list[float],
    production: np.ndarray | list[float],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute 10-quantile Population Stability Index (PSI) with epsilon floor."""
    ref = np.asarray(reference, dtype=float)
    prod = np.asarray(production, dtype=float)
    if ref.size == 0 or prod.size == 0:
        raise ValueError("Reference and production arrays must be non-empty")

    ref_p, prod_p = _bin_proportions(ref, prod, n_bins=n_bins, eps=eps)
    psi = float(np.sum((prod_p - ref_p) * np.log(prod_p / ref_p)))
    return round(max(0.0, psi), 6)


def compute_ks_test(
    reference: np.ndarray | list[float],
    production: np.ndarray | list[float],
) -> tuple[float, float]:
    """Compute tie-safe two-sample Kolmogorov-Smirnov test via scipy.stats.ks_2samp."""
    ref = np.asarray(reference, dtype=float)
    prod = np.asarray(production, dtype=float)
    if ref.size == 0 or prod.size == 0:
        raise ValueError("Samples must be non-empty")
    res = ks_2samp(ref, prod, method="auto")
    return round(float(res.statistic), 6), round(float(res.pvalue), 6)


def compute_js_and_wasserstein(
    reference: np.ndarray | list[float],
    production: np.ndarray | list[float],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Compute Jensen-Shannon distance (base 2, bounded in [0, 1]) and Wasserstein-1 distance."""
    ref = np.asarray(reference, dtype=float)
    prod = np.asarray(production, dtype=float)
    if ref.size == 0 or prod.size == 0:
        raise ValueError("Samples must be non-empty")

    ref_p, prod_p = _bin_proportions(ref, prod, n_bins=n_bins, eps=eps)
    js_val = float(jensenshannon(ref_p, prod_p, base=2.0))
    if math.isnan(js_val):
        js_val = 0.0
    w_dist = float(wasserstein_distance(ref, prod))
    return round(max(0.0, js_val), 6), round(max(0.0, w_dist), 6)


def compute_categorical_chi2(
    reference: pd.Series | list[str],
    production: pd.Series | list[str],
    *,
    feature_name: str = "category",
    is_causal: bool = True,
    alpha: float = 0.01,
) -> CategoricalFeatureDriftReport:
    """Compute categorical Chi-squared homogeneity test and unseen-category detection."""
    ref_s = pd.Series(reference, dtype="string").dropna()
    prod_s = pd.Series(production, dtype="string").dropna()
    if ref_s.empty or prod_s.empty:
        raise ValueError("Categorical reference and production series must be non-empty")

    ref_counts = ref_s.value_counts()
    prod_counts = prod_s.value_counts()
    categories = sorted(set(ref_counts.index.tolist()) | set(prod_counts.index.tolist()))
    unseen = sorted(set(prod_counts.index.tolist()) - set(ref_counts.index.tolist()))

    # Build 2 x K contingency table with +0.5 smoothing only if any column sum is 0 (impossible here)
    table = np.array(
        [
            [int(ref_counts.get(cat, 0)) for cat in categories],
            [int(prod_counts.get(cat, 0)) for cat in categories],
        ],
        dtype=float,
    )
    if table.shape[1] == 1:
        chi2_val, p_val, dof = 0.0, 1.0, 0
    else:
        chi2_raw, p_raw, dof_raw, _ = chi2_contingency(table, correction=False)
        chi2_val, p_val, dof = float(chi2_raw), float(p_raw), int(dof_raw)

    ref_dist = table[0] / table[0].sum()
    prod_dist = table[1] / table[1].sum()
    tvd = float(0.5 * np.sum(np.abs(ref_dist - prod_dist)))

    if (p_val < alpha and tvd >= 0.15) or len(unseen) >= 2:
        status = "CRITICAL"
    elif p_val < alpha or unseen or tvd >= 0.08:
        status = "WARNING"
    else:
        status = "OK"

    return CategoricalFeatureDriftReport(
        feature=feature_name,
        is_causal=is_causal,
        chi2_stat=round(chi2_val, 4),
        p_value=round(p_val, 6),
        dof=dof,
        total_variation_distance=round(tvd, 4),
        unseen_categories=unseen,
        status=status,
    )


def compute_embedding_centroid_shift(
    ref_embeddings: np.ndarray,
    prod_embeddings: np.ndarray,
    *,
    warn_threshold: float = 0.08,
    crit_threshold: float = 0.20,
) -> EmbeddingDriftReport:
    """Measure cosine centroid shift and L2 centroid shift for vector embeddings."""
    ref_arr = np.asarray(ref_embeddings, dtype=float)
    prod_arr = np.asarray(prod_embeddings, dtype=float)
    if ref_arr.ndim != 2 or prod_arr.ndim != 2 or ref_arr.shape[1] != prod_arr.shape[1]:
        raise ValueError("Embeddings must be 2D matrices with matching dimensionality")

    ref_centroid = ref_arr.mean(axis=0)
    prod_centroid = prod_arr.mean(axis=0)
    ref_norm = float(np.linalg.norm(ref_centroid))
    prod_norm = float(np.linalg.norm(prod_centroid))
    if ref_norm == 0.0 or prod_norm == 0.0:
        cosine_shift = 1.0
    else:
        cos_sim = float(np.dot(ref_centroid, prod_centroid) / (ref_norm * prod_norm))
        cos_sim = max(-1.0, min(1.0, cos_sim))
        cosine_shift = 1.0 - cos_sim

    l2_shift = float(np.linalg.norm(ref_centroid - prod_centroid))
    if cosine_shift >= crit_threshold:
        status = "CRITICAL"
    elif cosine_shift >= warn_threshold:
        status = "WARNING"
    else:
        status = "OK"

    return EmbeddingDriftReport(
        cosine_centroid_shift=round(max(0.0, cosine_shift), 6),
        l2_centroid_shift=round(max(0.0, l2_shift), 6),
        status=status,
    )


def compute_binary_f1(y_true: np.ndarray | list[int], scores: np.ndarray | list[float], threshold: float = 0.5) -> float:
    """Compute binary F1 score directly from ground-truth labels and probability scores."""
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(scores, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    denom = 2 * tp + fp + fn
    return round((2.0 * tp / denom) if denom > 0 else 0.0, 4)


def sustained_drift_gate(window_severities: list[str], *, required_consecutive: int = 2) -> str:
    """Suppress single-window alert spikes; page on-call only on consecutive CRITICAL windows."""
    if required_consecutive < 1:
        raise ValueError("required_consecutive must be >= 1")
    streak = 0
    for sev in window_severities:
        if sev == "CRITICAL":
            streak += 1
            if streak >= required_consecutive:
                return "PAGE_ONCALL"
        else:
            streak = 0
    return "SUPPRESS_NOISE"


class DriftPrometheusExporter:
    """Isolated Prometheus CollectorRegistry exporter for live multi-signal drift gauges."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.feature_psi = Gauge(
            "ml_feature_psi",
            "Population Stability Index per feature",
            ["model_version", "feature", "causal"],
            registry=self.registry,
        )
        self.feature_ks = Gauge(
            "ml_feature_ks_statistic",
            "Two-sample Kolmogorov-Smirnov statistic per feature",
            ["model_version", "feature"],
            registry=self.registry,
        )
        self.feature_wasserstein = Gauge(
            "ml_feature_wasserstein_distance",
            "Wasserstein-1 distance per feature",
            ["model_version", "feature"],
            registry=self.registry,
        )
        self.feature_js = Gauge(
            "ml_feature_js_distance",
            "Jensen-Shannon distance per feature",
            ["model_version", "feature"],
            registry=self.registry,
        )
        self.categorical_chi2_p = Gauge(
            "ml_categorical_chi2_pvalue",
            "Chi-squared homogeneity p-value for categorical features",
            ["model_version", "feature"],
            registry=self.registry,
        )
        self.prediction_psi = Gauge(
            "ml_prediction_psi",
            "Prediction score distribution PSI",
            ["model_version"],
            registry=self.registry,
        )
        self.embedding_cosine_shift = Gauge(
            "ml_embedding_cosine_shift",
            "Cosine distance between reference and production embedding centroids",
            ["model_version"],
            registry=self.registry,
        )
        self.concept_f1_drop = Gauge(
            "ml_concept_drift_f1_drop",
            "Observed F1 degradation under delayed ground-truth labels",
            ["model_version"],
            registry=self.registry,
        )

    def record(self, report: DriftEvaluationReport) -> None:
        mv = report.model_version
        for fname, frep in report.numeric_features.items():
            self.feature_psi.labels(mv, fname, str(frep.is_causal).lower()).set(frep.psi)
            self.feature_ks.labels(mv, fname).set(frep.ks_stat)
            self.feature_wasserstein.labels(mv, fname).set(frep.wasserstein)
            self.feature_js.labels(mv, fname).set(frep.js_distance)
        for cname, crep in report.categorical_features.items():
            self.categorical_chi2_p.labels(mv, cname).set(crep.p_value)
        if report.prediction_drift is not None:
            self.prediction_psi.labels(mv).set(report.prediction_drift.psi)
        if report.embedding_drift is not None:
            self.embedding_cosine_shift.labels(mv).set(report.embedding_drift.cosine_centroid_shift)
        if report.concept_report is not None and report.concept_report.f1_drop is not None:
            self.concept_f1_drop.labels(mv).set(report.concept_report.f1_drop)

    def scrape_text(self) -> str:
        return generate_latest(self.registry).decode("utf-8")


class MultiSignalDriftMonitor:
    """Evaluates numeric, categorical, prediction, embedding, and delayed-label concept drift."""

    def __init__(
        self,
        thresholds: DriftThresholds | None = None,
        exporter: DriftPrometheusExporter | None = None,
    ) -> None:
        self.thresholds = thresholds or DriftThresholds()
        self.exporter = exporter or DriftPrometheusExporter()

    def evaluate(
        self,
        *,
        model_version: str,
        ref_df: pd.DataFrame,
        prod_df: pd.DataFrame,
        numeric_features: list[str],
        categorical_features: list[str] | None = None,
        non_causal_features: set[str] | None = None,
        ref_scores: np.ndarray | list[float],
        prod_scores: np.ndarray | list[float],
        ref_embeddings: np.ndarray | None = None,
        prod_embeddings: np.ndarray | None = None,
        ref_labels: np.ndarray | list[int] | None = None,
        delayed_prod_labels: np.ndarray | list[int] | None = None,
    ) -> DriftEvaluationReport:
        t = self.thresholds
        non_causal = set(non_causal_features or set())
        cat_cols = list(categorical_features or [])
        n_prod = int(len(prod_df))

        if n_prod < t.min_sample_size:
            return DriftEvaluationReport(
                alert_id=f"DRIFT-{model_version}",
                model_version=model_version,
                sample_size=n_prod,
                severity="INSUFFICIENT_DATA",
                diagnosis="INSUFFICIENT_DATA",
                recommended_action="WAIT_FOR_MINIMUM_WINDOW_SAMPLES",
            )

        num_reports: dict[str, NumericFeatureDriftReport] = {}
        causal_breached: list[str] = []
        non_causal_shifted: list[str] = []

        for col in numeric_features:
            is_causal = col not in non_causal
            ref_vals = ref_df[col].to_numpy(dtype=float)
            prod_vals = prod_df[col].to_numpy(dtype=float)
            psi = compute_psi(ref_vals, prod_vals)
            ks_stat, ks_p = compute_ks_test(ref_vals, prod_vals)
            js_dist, w_dist = compute_js_and_wasserstein(ref_vals, prod_vals)

            if psi >= t.psi_crit or js_dist >= t.js_crit:
                status = "CRITICAL"
            elif psi >= t.psi_warn or js_dist >= t.js_warn or ks_p < t.ks_alpha:
                status = "WARNING"
            else:
                status = "OK"

            num_reports[col] = NumericFeatureDriftReport(
                feature=col,
                is_causal=is_causal,
                psi=psi,
                ks_stat=ks_stat,
                ks_pvalue=ks_p,
                js_distance=js_dist,
                wasserstein=w_dist,
                status=status,
            )
            if status != "OK":
                if is_causal:
                    causal_breached.append(col)
                else:
                    non_causal_shifted.append(col)

        cat_reports: dict[str, CategoricalFeatureDriftReport] = {}
        for col in cat_cols:
            is_causal = col not in non_causal
            crep = compute_categorical_chi2(
                ref_df[col],
                prod_df[col],
                feature_name=col,
                is_causal=is_causal,
                alpha=t.chi2_alpha,
            )
            cat_reports[col] = crep
            if crep.status != "OK":
                if is_causal:
                    causal_breached.append(col)
                else:
                    non_causal_shifted.append(col)

        ref_s_arr = np.asarray(ref_scores, dtype=float)
        prod_s_arr = np.asarray(prod_scores, dtype=float)
        pred_psi = compute_psi(ref_s_arr, prod_s_arr)
        pred_ks, pred_ks_p = compute_ks_test(ref_s_arr, prod_s_arr)
        _, pred_w = compute_js_and_wasserstein(ref_s_arr, prod_s_arr)
        ref_pos = float(np.mean(ref_s_arr >= 0.5))
        prod_pos = float(np.mean(prod_s_arr >= 0.5))
        pred_status = (
            "CRITICAL"
            if pred_psi >= t.psi_crit
            else ("WARNING" if (pred_psi >= t.psi_warn or pred_ks_p < t.ks_alpha) else "OK")
        )
        pred_report = PredictionDriftReport(
            psi=pred_psi,
            ks_stat=pred_ks,
            ks_pvalue=pred_ks_p,
            wasserstein=pred_w,
            ref_positive_rate=round(ref_pos, 4),
            prod_positive_rate=round(prod_pos, 4),
            positive_rate_delta=round(prod_pos - ref_pos, 4),
            status=pred_status,
        )

        emb_report: EmbeddingDriftReport | None = None
        if ref_embeddings is not None and prod_embeddings is not None:
            emb_report = compute_embedding_centroid_shift(
                ref_embeddings,
                prod_embeddings,
                warn_threshold=t.embedding_cosine_warn,
                crit_threshold=t.embedding_cosine_crit,
            )

        if ref_labels is not None and delayed_prod_labels is not None:
            ref_f1 = compute_binary_f1(ref_labels, ref_s_arr)
            delayed_f1 = compute_binary_f1(delayed_prod_labels, prod_s_arr)
            f1_drop = round(ref_f1 - delayed_f1, 4)
            concept_report = DelayedLabelConceptReport(
                labels_available=True,
                ref_f1=ref_f1,
                delayed_f1=delayed_f1,
                f1_drop=f1_drop,
                concept_drift_confirmed=f1_drop > t.max_f1_drop,
            )
        else:
            concept_report = DelayedLabelConceptReport(labels_available=False)

        # Attribution logic: distinguish harmless non-causal covariate noise from real concept/causal drift
        causal_critical = any(
            num_reports[c].status == "CRITICAL" for c in num_reports if num_reports[c].is_causal
        ) or any(
            cat_reports[c].status == "CRITICAL" for c in cat_reports if cat_reports[c].is_causal
        )
        emb_critical = emb_report is not None and emb_report.status == "CRITICAL"
        emb_warning = emb_report is not None and emb_report.status == "WARNING"

        if concept_report.concept_drift_confirmed:
            severity = "CRITICAL"
            diagnosis = "CONCEPT_DRIFT_CONFIRMED"
            action = "PAGE_ONCALL_AND_TRIGGER_RETRAINING"
        elif causal_critical or pred_report.status == "CRITICAL" or emb_critical:
            severity = "CRITICAL"
            diagnosis = "PROXY_DRIFT_PENDING_LABELS"
            action = "ESCALATE_SHADOW_AUDIT_AND_COLLECT_LABELS"
        elif causal_breached or pred_report.status == "WARNING" or emb_warning:
            severity = "WARNING"
            diagnosis = "PROXY_DRIFT_PENDING_LABELS"
            action = "INCREASE_SAMPLING_AND_SCHEDULE_REVIEW"
        elif non_causal_shifted:
            # Non-causal feature shifted, predictions & delayed labels remain healthy -> suppress retrain!
            severity = "HEALTHY"
            diagnosis = "HARMLESS_COVARIATE_NOISE"
            action = "LOG_NOISE_SUPPRESS_RETRAIN"
        else:
            severity = "HEALTHY"
            diagnosis = "HEALTHY"
            action = "NONE"

        report = DriftEvaluationReport(
            alert_id=f"DRIFT-{model_version}",
            model_version=model_version,
            sample_size=n_prod,
            severity=severity,
            diagnosis=diagnosis,
            recommended_action=action,
            causal_breached_features=causal_breached,
            non_causal_shifted_features=non_causal_shifted,
            numeric_features=num_reports,
            categorical_features=cat_reports,
            prediction_drift=pred_report,
            embedding_drift=emb_report,
            concept_report=concept_report,
        )
        self.exporter.record(report)
        return report


def run_monitoring_scenarios() -> dict[str, Any]:
    """Run four canonical production drift scenarios with isolated Prometheus metrics."""
    rng = np.random.default_rng(42)
    n = 600

    # Reference baseline window
    ref_df = pd.DataFrame(
        {
            "order_amount": rng.normal(120.0, 20.0, n),
            "account_age_days": rng.normal(360.0, 90.0, n),
            "ui_banner_jitter": rng.normal(5.0, 1.0, n),  # non-causal UI telemetry feature
            "payment_channel": rng.choice(["mada", "card", "apple_pay"], size=n, p=[0.50, 0.35, 0.15]),
        }
    )
    ref_logit = 0.04 * (ref_df["order_amount"] - 120.0) - 0.012 * (ref_df["account_age_days"] - 360.0)
    ref_scores = 1.0 / (1.0 + np.exp(-ref_logit.to_numpy()))
    ref_labels = (ref_scores >= 0.5).astype(int)
    ref_emb = rng.normal(loc=[1.0, 0.2, 0.1, 0.0], scale=0.12, size=(n, 4))

    # Scenario 1: Healthy production window
    prod_healthy = pd.DataFrame(
        {
            "order_amount": rng.normal(120.6, 20.2, n),
            "account_age_days": rng.normal(358.0, 91.0, n),
            "ui_banner_jitter": rng.normal(5.05, 1.0, n),
            "payment_channel": rng.choice(["mada", "card", "apple_pay"], size=n, p=[0.49, 0.36, 0.15]),
        }
    )
    healthy_scores = 1.0 / (
        1.0 + np.exp(-(0.04 * (prod_healthy["order_amount"] - 120.0) - 0.012 * (prod_healthy["account_age_days"] - 360.0)).to_numpy())
    )
    healthy_labels = (healthy_scores >= 0.5).astype(int)
    healthy_emb = rng.normal(loc=[1.01, 0.19, 0.11, 0.0], scale=0.12, size=(n, 4))

    # Scenario 2: Harmless covariate noise on non-causal feature (`ui_banner_jitter` jumps 5 -> 18)
    # Causal features, predictions, and delayed labels stay stable!
    prod_harmless = prod_healthy.copy()
    prod_harmless["ui_banner_jitter"] = rng.normal(18.0, 3.5, n)

    # Scenario 3: Severe multi-signal covariate + categorical + embedding + prediction drift (labels delayed)
    prod_proxy_drift = pd.DataFrame(
        {
            "order_amount": rng.normal(195.0, 35.0, n),
            "account_age_days": rng.normal(240.0, 80.0, n),
            "ui_banner_jitter": rng.normal(5.1, 1.0, n),
            "payment_channel": rng.choice(["mada", "card", "bnpl_new", "crypto_new"], size=n, p=[0.20, 0.25, 0.35, 0.20]),
        }
    )
    drifted_scores = 1.0 / (
        1.0 + np.exp(-(0.04 * (prod_proxy_drift["order_amount"] - 120.0) - 0.012 * (prod_proxy_drift["account_age_days"] - 360.0)).to_numpy())
    )
    drifted_emb = rng.normal(loc=[0.1, 0.9, -0.4, 0.6], scale=0.15, size=(n, 4))

    # Scenario 4: Pure Concept Drift under delayed labels — P(X) & P(y_hat) are stable, but P(Y|X) shifts!
    concept_delayed_labels = healthy_labels.copy()
    flip_idx = rng.choice(n, size=int(0.35 * n), replace=False)
    concept_delayed_labels[flip_idx] = 1 - concept_delayed_labels[flip_idx]

    monitor = MultiSignalDriftMonitor()
    r_healthy = monitor.evaluate(
        model_version="v3.1-healthy",
        ref_df=ref_df,
        prod_df=prod_healthy,
        numeric_features=["order_amount", "account_age_days", "ui_banner_jitter"],
        categorical_features=["payment_channel"],
        non_causal_features={"ui_banner_jitter"},
        ref_scores=ref_scores,
        prod_scores=healthy_scores,
        ref_embeddings=ref_emb,
        prod_embeddings=healthy_emb,
        ref_labels=ref_labels,
        delayed_prod_labels=healthy_labels,
    )
    r_harmless = monitor.evaluate(
        model_version="v3.1-noise",
        ref_df=ref_df,
        prod_df=prod_harmless,
        numeric_features=["order_amount", "account_age_days", "ui_banner_jitter"],
        categorical_features=["payment_channel"],
        non_causal_features={"ui_banner_jitter"},
        ref_scores=ref_scores,
        prod_scores=healthy_scores,
        ref_embeddings=ref_emb,
        prod_embeddings=healthy_emb,
        ref_labels=ref_labels,
        delayed_prod_labels=healthy_labels,
    )
    r_proxy = monitor.evaluate(
        model_version="v3.1-proxy",
        ref_df=ref_df,
        prod_df=prod_proxy_drift,
        numeric_features=["order_amount", "account_age_days", "ui_banner_jitter"],
        categorical_features=["payment_channel"],
        non_causal_features={"ui_banner_jitter"},
        ref_scores=ref_scores,
        prod_scores=drifted_scores,
        ref_embeddings=ref_emb,
        prod_embeddings=drifted_emb,
        ref_labels=ref_labels,
        delayed_prod_labels=None,  # delayed labels not yet arrived!
    )
    r_concept = monitor.evaluate(
        model_version="v3.1-concept",
        ref_df=ref_df,
        prod_df=prod_healthy,
        numeric_features=["order_amount", "account_age_days", "ui_banner_jitter"],
        categorical_features=["payment_channel"],
        non_causal_features={"ui_banner_jitter"},
        ref_scores=ref_scores,
        prod_scores=healthy_scores,
        ref_embeddings=ref_emb,
        prod_embeddings=healthy_emb,
        ref_labels=ref_labels,
        delayed_prod_labels=concept_delayed_labels,
    )

    return {
        "monitor": monitor,
        "reports": {
            "healthy": r_healthy,
            "harmless_noise": r_harmless,
            "proxy_drift": r_proxy,
            "concept_drift": r_concept,
        },
        "prometheus_metrics": monitor.exporter.scrape_text(),
    }


def main() -> int:
    result = run_monitoring_scenarios()
    reps = result["reports"]
    for name, rep in reps.items():
        print(
            f"[{name}] severity={rep.severity} | diagnosis={rep.diagnosis} | "
            f"action={rep.recommended_action} | causal={rep.causal_breached_features} | "
            f"non_causal={rep.non_causal_shifted_features}"
        )

    assert compute_ks_test([1.0] * 100, [1.0] * 100) == (0.0, 1.0)
    assert compute_psi([5.0] * 100, [5.0] * 100) == 0.0
    assert reps["healthy"].diagnosis == "HEALTHY"
    assert reps["harmless_noise"].diagnosis == "HARMLESS_COVARIATE_NOISE"
    assert reps["harmless_noise"].severity == "HEALTHY"
    assert reps["proxy_drift"].diagnosis == "PROXY_DRIFT_PENDING_LABELS"
    assert reps["proxy_drift"].severity == "CRITICAL"
    assert reps["concept_drift"].diagnosis == "CONCEPT_DRIFT_CONFIRMED"
    assert reps["concept_drift"].severity == "CRITICAL"
    assert "ml_feature_psi" in result["prometheus_metrics"]
    assert sustained_drift_gate(["HEALTHY", "CRITICAL", "HEALTHY"]) == "SUPPRESS_NOISE"
    assert sustained_drift_gate(["HEALTHY", "CRITICAL", "CRITICAL"]) == "PAGE_ONCALL"

    print("Station 12 multi-signal drift monitoring checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
