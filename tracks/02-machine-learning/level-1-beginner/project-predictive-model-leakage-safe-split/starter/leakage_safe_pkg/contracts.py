"""Pydantic v2 Prediction-Point & Business Cost Contracts blocking post-event leakage."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import confusion_matrix

from .dataset import (
    ENTITY_COL,
    POST_EVENT_LEAKY_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    TIME_COL,
)


class PredictionPointContract(BaseModel):
    """Strict Pydantic v2 contract rejecting post-event leaky columns before model training."""

    model_config = ConfigDict(frozen=True)

    entity_col: str = Field(default=ENTITY_COL, min_length=1)
    time_col: str = Field(default=TIME_COL, min_length=1)
    target_col: str = Field(default=TARGET_COL, min_length=1)
    allowed_features: tuple[str, ...] = Field(default=SAFE_FEATURES)
    forbidden_post_event_cols: tuple[str, ...] = Field(default=POST_EVENT_LEAKY_COLUMNS)
    label_horizon_days: int = Field(default=7, ge=0)
    embargo_days: int = Field(default=7, ge=0)

    @model_validator(mode="after")
    def _validate_disjoint_schema(self) -> PredictionPointContract:
        allowed_set = set(self.allowed_features)
        forbidden_set = set(self.forbidden_post_event_cols)
        meta_set = {self.entity_col, self.time_col, self.target_col}

        leaked = allowed_set & forbidden_set
        if leaked:
            raise ValueError(
                f"PredictionPointContract violation: forbidden post-event column(s) {sorted(leaked)} "
                "cannot appear in allowed_features."
            )
        meta_overlap = allowed_set & meta_set
        if meta_overlap:
            raise ValueError(
                f"PredictionPointContract violation: metadata/target column(s) {sorted(meta_overlap)} "
                "cannot appear in allowed_features."
            )
        return self

    def validate_feature_columns(self, feature_cols: Sequence[str]) -> list[str]:
        """Validate a candidate feature list and raise ValueError if any post-event or disallowed column is present."""
        cols = list(feature_cols)
        if not cols:
            raise ValueError("Feature column list must be non-empty.")

        forbidden_present = sorted(set(cols) & set(self.forbidden_post_event_cols))
        if forbidden_present:
            raise ValueError(
                f"Post-event leakage blocked by PredictionPointContract: {forbidden_present} "
                "occur after prediction time and cannot enter training."
            )

        meta_present = sorted(set(cols) & {self.entity_col, self.time_col, self.target_col})
        if meta_present:
            raise ValueError(
                f"Identifier/target column(s) blocked by PredictionPointContract: {meta_present}."
            )

        unknown = sorted(set(cols) - set(self.allowed_features))
        if unknown:
            raise ValueError(
                f"Unregistered column(s) blocked by PredictionPointContract: {unknown}."
            )
        return cols

    def extract_safe_features(
        self,
        df: pd.DataFrame,
        requested_features: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Validate requested columns (defaulting to allowed_features) and return a clean feature DataFrame."""
        cols = self.validate_feature_columns(
            self.allowed_features if requested_features is None else requested_features
        )
        missing = sorted(set(cols) - set(df.columns))
        if missing:
            raise ValueError(f"Input DataFrame missing required contract column(s): {missing}.")
        return df[cols].copy()


class CostMatrixConfig(BaseModel):
    """Asymmetric business cost matrix for validation-only threshold selection."""

    model_config = ConfigDict(frozen=True)

    fp_cost_sar: float = Field(default=40.0, gt=0.0)
    fn_cost_sar: float = Field(default=240.0, gt=0.0)
    n_threshold_grid: int = Field(default=161, ge=21, le=2001)

    def evaluate_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
        """Compute total and per-record expected cost E[Cost(tau)] = C_FP * FP + C_FN * FN."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        total_cost = float(self.fp_cost_sar * fp + self.fn_cost_sar * fn)
        n = max(int(len(y_true)), 1)
        return {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "total_cost_sar": total_cost,
            "mean_cost_per_row_sar": total_cost / n,
        }
