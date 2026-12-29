"""Multi-signal drift monitoring engine (KS, 10-quantile PSI, Jensen-Shannon, Chi2) + SQLite TTL + isolated Prometheus."""

from __future__ import annotations

import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from prometheus_client import CollectorRegistry, Counter as PromCounter, Gauge, generate_latest
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp

from .schemas import DriftMetricsReport


def compute_psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    """Compute Population Stability Index across 10 reference quantile bins with epsilon smoothing."""
    ref_arr = np.asarray(reference, dtype=np.float64)
    cur_arr = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(ref_arr, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref_arr, bins=edges)
    cur_hist, _ = np.histogram(cur_arr, bins=edges)
    eps = 1e-6
    ref_p = np.clip(ref_hist / max(len(ref_arr), 1), eps, 1.0)
    cur_p = np.clip(cur_hist / max(len(cur_arr), 1), eps, 1.0)
    ref_p = ref_p / ref_p.sum()
    cur_p = cur_p / cur_p.sum()
    psi_val = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    return round(max(0.0, psi_val), 6)


def compute_ks_test(reference: list[float], current: list[float]) -> tuple[float, float]:
    """Run tie-safe two-sample Kolmogorov-Smirnov test via scipy.stats.ks_2samp."""
    res = ks_2samp(np.asarray(reference, dtype=np.float64), np.asarray(current, dtype=np.float64), method="auto")
    return round(float(res.statistic), 6), round(float(res.pvalue), 6)


def compute_js_distance(reference: list[float], current: list[float], bins: int = 10) -> float:
    """Compute bounded Jensen-Shannon distance in [0, 1] over shared quantile edges."""
    ref_arr = np.asarray(reference, dtype=np.float64)
    cur_arr = np.asarray(current, dtype=np.float64)
    edges = np.unique(np.quantile(ref_arr, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_hist, _ = np.histogram(ref_arr, bins=edges)
    c_hist, _ = np.histogram(cur_arr, bins=edges)
    eps = 1e-6
    r_prob = (r_hist + eps) / (r_hist.sum() + eps * len(r_hist))
    c_prob = (c_hist + eps) / (c_hist.sum() + eps * len(c_hist))
    return round(float(jensenshannon(r_prob, c_prob, base=2.0)), 6)


def compute_categorical_chi2_pvalue(reference_cats: list[str], current_cats: list[str]) -> float:
    """Run Chi-squared contingency test for categorical feature distribution shift."""
    vocab = sorted(set(reference_cats) | set(current_cats))
    if len(vocab) < 2:
        return 1.0
    ref_counts = Counter(reference_cats)
    cur_counts = Counter(current_cats)
    table = np.array(
        [[ref_counts.get(cat, 0) + 1 for cat in vocab], [cur_counts.get(cat, 0) + 1 for cat in vocab]],
        dtype=np.float64,
    )
    _, pvalue, _, _ = chi2_contingency(table)
    return round(float(pvalue), 6)


class DriftMonitorEngine:
    """Isolated SQLite TTL freshness store + multi-signal drift evaluator + isolated Prometheus registry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS online_features (
                entity_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                feature_value REAL NOT NULL,
                event_ts INTEGER NOT NULL,
                ttl_seconds INTEGER NOT NULL,
                PRIMARY KEY (entity_id, feature_name)
            )
            """
        )
        self.conn.commit()

        # Isolated CollectorRegistry — zero global Prometheus state collisions in pytest -n auto!
        self.registry = CollectorRegistry()
        self.psi_gauge = Gauge(
            "sdc_drift_psi_score",
            "Population Stability Index for monitored model window",
            ["model_id"],
            registry=self.registry,
        )
        self.ks_gauge = Gauge(
            "sdc_drift_ks_statistic",
            "Kolmogorov-Smirnov D statistic for monitored model window",
            ["model_id"],
            registry=self.registry,
        )
        self.js_gauge = Gauge(
            "sdc_drift_js_distance",
            "Jensen-Shannon distance for monitored model window",
            ["model_id"],
            registry=self.registry,
        )
        self.alerts_counter = PromCounter(
            "sdc_drift_evaluations_total",
            "Total drift window evaluations by model and severity",
            ["model_id", "severity"],
            registry=self.registry,
        )
        self.retrain_counter = PromCounter(
            "sdc_retrain_runs_total",
            "Total automated retraining runs by outcome status",
            ["model_name", "status"],
            registry=self.registry,
        )

    def close(self) -> None:
        self.conn.close()

    def upsert_feature(
        self, entity_id: str, feature_name: str, value: float, event_ts: int, ttl_seconds: int = 600
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO online_features VALUES (?, ?, ?, ?, ?)",
            (entity_id, feature_name, value, event_ts, ttl_seconds),
        )
        self.conn.commit()

    def check_feature_freshness(self, entity_id: str, feature_name: str, now_ts: int) -> bool:
        row = self.conn.execute(
            "SELECT event_ts, ttl_seconds FROM online_features WHERE entity_id = ? AND feature_name = ?",
            (entity_id, feature_name),
        ).fetchone()
        if row is None:
            return False
        age = now_ts - int(row["event_ts"])
        return 0 <= age <= int(row["ttl_seconds"])

    def evaluate(
        self,
        model_id: str,
        reference_scores: list[float],
        current_scores: list[float],
        entity_id: str,
        feature_name: str,
        now_ts: int,
        *,
        reference_categories: list[str] | None = None,
        current_categories: list[str] | None = None,
    ) -> tuple[Literal["HEALTHY", "WARNING", "CRITICAL"], str, DriftMetricsReport]:
        fresh = self.check_feature_freshness(entity_id, feature_name, now_ts)
        psi = compute_psi(reference_scores, current_scores)
        ks_stat, ks_pval = compute_ks_test(reference_scores, current_scores)
        js_dist = compute_js_distance(reference_scores, current_scores)
        chi2_pval: float | None = None
        if reference_categories and current_categories:
            chi2_pval = compute_categorical_chi2_pvalue(reference_categories, current_categories)

        severity: Literal["HEALTHY", "WARNING", "CRITICAL"] = "HEALTHY"
        reason = "within_thresholds"
        if not fresh:
            severity = "CRITICAL"
            reason = "stale_online_feature_ttl"
        elif psi >= 0.25 or (ks_stat >= 0.25 and ks_pval < 0.01):
            severity = "CRITICAL"
            reason = "severe_distribution_drift"
        elif psi >= 0.10 or js_dist >= 0.15 or (chi2_pval is not None and chi2_pval < 0.01):
            severity = "WARNING"
            reason = "moderate_distribution_shift"

        self.psi_gauge.labels(model_id=model_id).set(psi)
        self.ks_gauge.labels(model_id=model_id).set(ks_stat)
        self.js_gauge.labels(model_id=model_id).set(js_dist)
        self.alerts_counter.labels(model_id=model_id, severity=severity).inc()

        report = DriftMetricsReport(
            psi=psi,
            ks_statistic=ks_stat,
            ks_pvalue=ks_pval,
            js_distance=js_dist,
            chi2_pvalue=chi2_pval,
            feature_fresh=fresh,
        )
        return severity, reason, report

    def record_retrain_outcome(self, model_name: str, status: str) -> None:
        self.retrain_counter.labels(model_name=model_name, status=status).inc()

    def render_prometheus_metrics(self) -> bytes:
        return generate_latest(self.registry)
