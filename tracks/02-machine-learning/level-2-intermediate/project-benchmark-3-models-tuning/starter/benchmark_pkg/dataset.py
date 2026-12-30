"""Deterministic imbalanced (~4%) grouped tabular dataset generator with zero entity overlap across train_val and locked test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import StratifiedGroupKFold

NUMERIC_FEATURES: tuple[str, ...] = (
    "tx_velocity_z",
    "utilization_ratio",
    "revolving_balance_z",
    "account_tenure_months",
    "avg_ticket_sar",
    "past_due_count",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "channel_type",
    "region_tier",
)


class DatasetConfig(BaseModel):
    """Validated generator configuration for the Level 2 capstone dataset."""

    n_entities: int = Field(default=400, ge=120, le=2000)
    rows_per_entity: int = Field(default=5, ge=2, le=12)
    target_prevalence: float = Field(default=0.04, ge=0.02, le=0.10)
    missing_rate: float = Field(default=0.04, ge=0.0, le=0.15)
    seed: int = Field(default=42, ge=0)


@dataclass
class BenchmarkDatasetSplit:
    """Strictly entity-disjoint train_val and locked test dataset container."""

    X_train_val: pd.DataFrame
    y_train_val: np.ndarray
    groups_train_val: np.ndarray
    cohorts_train_val: pd.Series
    X_test: pd.DataFrame
    y_test: np.ndarray
    groups_test: np.ndarray
    cohorts_test: pd.Series
    overall_prevalence: float
    shared_entity_count: int


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def generate_imbalanced_grouped_dataset(config: DatasetConfig | None = None) -> BenchmarkDatasetSplit:
    """Generate ~2,000 imbalanced (~4% positive) mixed-type grouped rows with missingness & thin-file error cohort."""
    cfg = config or DatasetConfig()
    rng = np.random.default_rng(cfg.seed)
    n_rows = cfg.n_entities * cfg.rows_per_entity

    entity_ids = np.repeat(np.arange(cfg.n_entities, dtype=np.int64), cfg.rows_per_entity)
    entity_cohorts = rng.choice(["enterprise", "midmarket", "new_thin_file"], size=cfg.n_entities, p=[0.42, 0.36, 0.22])
    cohorts = np.repeat(entity_cohorts, cfg.rows_per_entity)

    entity_channels = rng.choice(["mobile_app", "web_portal", "pos_terminal"], size=cfg.n_entities, p=[0.50, 0.30, 0.20])
    entity_regions = rng.choice(["riyadh", "jeddah", "dammam", "regional"], size=cfg.n_entities, p=[0.38, 0.27, 0.20, 0.15])
    channel_col = np.repeat(entity_channels, cfg.rows_per_entity)
    region_col = np.repeat(entity_regions, cfg.rows_per_entity)

    # Entity-level latent risk + row-level signals (including nonlinear interaction & collinearity)
    ent_vel = np.repeat(rng.normal(0.0, 0.65, cfg.n_entities), cfg.rows_per_entity)
    tx_vel = ent_vel + rng.normal(0.0, 0.75, n_rows)
    util = np.clip(rng.normal(0.45, 0.22, n_rows), 0.02, 0.99)
    revolving_z = (util - 0.45) / 0.22 + rng.normal(0.0, 0.30, n_rows)
    tenure = np.clip(rng.normal(32.0, 16.0, n_rows), 1.0, 96.0)
    avg_ticket = np.exp(rng.normal(6.0, 0.65, n_rows))  # SAR mixed scale
    past_due = rng.poisson(lam=0.55, size=n_rows).astype(np.float64)

    # Crisp nonlinear interaction signal so LightGBM & RandomForest beat LogisticRegression with high PR-AUC/ROC-AUC
    util_centered = util - 0.45
    nonlinear_xor = (
        3.20 * ((tx_vel > 0.35) & (util > 0.48)).astype(np.float64)
        + 2.50 * ((past_due >= 1.0) & (tenure < 26.0)).astype(np.float64)
        + 2.20 * ((tx_vel < -0.60) & (util > 0.65)).astype(np.float64)
    )
    channel_boost = np.where(channel_col == "web_portal", 0.55, 0.0)
    region_boost = np.where(region_col == "regional", 0.35, 0.0)

    # Hidden unmodeled cohort hazard uniform across new_thin_file (unobservable from model features -> genuine FNR blind spot!)
    thin_file_hidden = np.where(cohorts == "new_thin_file", 2.15, 0.0)

    raw_signal = (
        0.95 * tx_vel
        + 1.35 * util_centered
        + 0.45 * revolving_z
        - 0.030 * tenure
        + 0.55 * past_due
        + nonlinear_xor
        + channel_boost
        + region_boost
        + thin_file_hidden
        + rng.normal(0.0, 0.30, n_rows)
    )

    # Bisection for exact target prevalence (~4%)
    lo, hi = -12.0, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.mean(_sigmoid(raw_signal + mid))) > cfg.target_prevalence:
            hi = mid
        else:
            lo = mid
    y = (rng.uniform(0.0, 1.0, n_rows) < _sigmoid(raw_signal + 0.5 * (lo + hi))).astype(np.int64)

    X_df = pd.DataFrame(
        {
            "tx_velocity_z": tx_vel,
            "utilization_ratio": util,
            "revolving_balance_z": revolving_z,
            "account_tenure_months": tenure,
            "avg_ticket_sar": avg_ticket,
            "past_due_count": past_due,
            "channel_type": channel_col,
            "region_tier": region_col,
        }
    )

    # Inject controlled missingness on numeric columns to exercise leak-free SimpleImputer inside Pipelines
    if cfg.missing_rate > 0.0:
        for col in ("tx_velocity_z", "account_tenure_months", "avg_ticket_sar"):
            mask = rng.uniform(0.0, 1.0, n_rows) < cfg.missing_rate
            X_df.loc[mask, col] = np.nan

    # Split into train_val (75%) and locked test (25%) using StratifiedGroupKFold(4) -> ZERO entity overlap!
    outer_sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=cfg.seed)
    train_val_idx, test_idx = next(outer_sgkf.split(X_df, y, groups=entity_ids))

    shared_entities = set(entity_ids[train_val_idx]).intersection(set(entity_ids[test_idx]))
    assert len(shared_entities) == 0, "Entity leakage detected between train_val and locked test!"

    return BenchmarkDatasetSplit(
        X_train_val=X_df.iloc[train_val_idx].reset_index(drop=True),
        y_train_val=y[train_val_idx],
        groups_train_val=entity_ids[train_val_idx],
        cohorts_train_val=pd.Series(cohorts[train_val_idx], name="cohort"),
        X_test=X_df.iloc[test_idx].reset_index(drop=True),
        y_test=y[test_idx],
        groups_test=entity_ids[test_idx],
        cohorts_test=pd.Series(cohorts[test_idx], name="cohort"),
        overall_prevalence=float(np.mean(y)),
        shared_entity_count=len(shared_entities),
    )
