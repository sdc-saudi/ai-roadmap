"""Pandera data contracts and deterministic credit-risk dataset generators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

FEATURE_NAMES: tuple[str, ...] = (
    "debt_ratio",
    "late_payments",
    "income_norm",
    "credit_utilization",
)

INFERENCE_SCHEMA = pa.DataFrameSchema(
    {
        "debt_ratio": pa.Column(float, checks=pa.Check.in_range(0.0, 5.0), nullable=False),
        "late_payments": pa.Column(float, checks=pa.Check.in_range(0.0, 30.0), nullable=False),
        "income_norm": pa.Column(float, checks=pa.Check.in_range(0.0, 10.0), nullable=False),
        "credit_utilization": pa.Column(float, checks=pa.Check.in_range(0.0, 2.0), nullable=False),
    },
    strict=True,
    coerce=True,
)

TRAINING_SCHEMA = INFERENCE_SCHEMA.add_columns(
    {
        "default_risk": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
    }
)


def validate_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate labeled training/golden dataset against strict Pandera contract."""
    return TRAINING_SCHEMA.validate(df, lazy=True)


def validate_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate online inference DataFrame against strict Pandera contract."""
    return INFERENCE_SCHEMA.validate(df, lazy=True)


def build_credit_risk_datasets(
    n_train: int = 320,
    n_golden: int = 120,
    seed: int = 42,
    label_noise: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic Pandera-compliant train and golden evaluation datasets."""
    rng = np.random.default_rng(seed)

    def _make_split(n: int, noise: float) -> pd.DataFrame:
        debt = rng.uniform(0.05, 1.50, size=n)
        late = rng.integers(0, 7, size=n).astype(float)
        income = rng.uniform(0.40, 4.50, size=n)
        util = rng.uniform(0.05, 1.15, size=n)
        logit = 2.6 * debt + 0.75 * late - 1.05 * income + 2.1 * util - 1.75
        probs = 1.0 / (1.0 + np.exp(-logit))
        labels = (probs >= 0.5).astype(int)
        if noise > 0.0:
            flip_mask = rng.random(size=n) < noise
            labels = np.where(flip_mask, 1 - labels, labels)
        return pd.DataFrame(
            {
                "debt_ratio": np.round(debt, 4),
                "late_payments": late,
                "income_norm": np.round(income, 4),
                "credit_utilization": np.round(util, 4),
                "default_risk": labels.astype(int),
            }
        )

    train_df = validate_training_frame(_make_split(n_train, label_noise))
    golden_df = validate_training_frame(_make_split(n_golden, 0.0))
    return train_df, golden_df
