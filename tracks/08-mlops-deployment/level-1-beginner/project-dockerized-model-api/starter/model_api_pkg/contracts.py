"""Declarative Pandera data contracts shared between training and REST inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

NUMERIC_FEATURES: tuple[str, ...] = (
    "debt_ratio",
    "late_payments",
    "income_norm",
    "credit_utilization",
)
ALLOWED_REGIONS: tuple[str, ...] = ("riyadh-1", "jeddah-1", "dammam-1")
ALL_FEATURE_COLUMNS: tuple[str, ...] = (*NUMERIC_FEATURES, "region")


def _series_is_finite(series: pd.Series) -> bool:
    return bool(np.isfinite(series.to_numpy(dtype=np.float64)).all())


FEATURE_CONTRACT = pa.DataFrameSchema(
    columns={
        "debt_ratio": pa.Column(
            float,
            checks=[
                pa.Check.in_range(0.0, 1.5),
                pa.Check(_series_is_finite, name="finite_debt_ratio"),
            ],
            nullable=False,
            coerce=False,
        ),
        "late_payments": pa.Column(
            float,
            checks=[
                pa.Check.in_range(0.0, 24.0),
                pa.Check(_series_is_finite, name="finite_late_payments"),
            ],
            nullable=False,
            coerce=False,
        ),
        "income_norm": pa.Column(
            float,
            checks=[
                pa.Check.in_range(-4.0, 6.0),
                pa.Check(_series_is_finite, name="finite_income_norm"),
            ],
            nullable=False,
            coerce=False,
        ),
        "credit_utilization": pa.Column(
            float,
            checks=[
                pa.Check.in_range(0.0, 1.0),
                pa.Check(_series_is_finite, name="finite_credit_utilization"),
            ],
            nullable=False,
            coerce=False,
        ),
        "region": pa.Column(
            str,
            checks=pa.Check.isin(list(ALLOWED_REGIONS)),
            nullable=False,
            coerce=False,
        ),
    },
    strict=True,
    ordered=False,
)

TRAINING_CONTRACT = FEATURE_CONTRACT.add_columns(
    {
        "label": pa.Column(
            int,
            checks=pa.Check.isin([0, 1]),
            nullable=False,
            coerce=False,
        )
    }
)


def validate_inference_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an incoming inference feature batch against the Pandera contract."""
    return FEATURE_CONTRACT.validate(df, lazy=True)


def validate_training_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a labeled training DataFrame against the Pandera contract."""
    return TRAINING_CONTRACT.validate(df, lazy=True)
