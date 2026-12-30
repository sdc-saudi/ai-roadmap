"""Leakage-safe splitters: StratifiedGroupKFold, PurgedEmbargoedTimeSeriesSplit, and Locked Holdout Audit."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import BaseCrossValidator, StratifiedGroupKFold

from .dataset import ENTITY_COL, TARGET_COL, TIME_COL


class SplitAuditReport(BaseModel):
    """Pydantic audit report verifying zero entity overlap and strict '<' purge + embargo separation."""

    model_config = ConfigDict(frozen=True)

    train_rows: int = Field(gt=0)
    eval_rows: int = Field(gt=0)
    shared_entities: int = Field(ge=0)
    max_train_time: int
    min_eval_time: int
    required_gap_days: int = Field(ge=0)
    actual_gap_days: int
    entity_disjoint_ok: bool
    strict_temporal_ok: bool


def assert_leakage_free_split(
    df: pd.DataFrame,
    train_idx: np.ndarray | Sequence[int],
    eval_idx: np.ndarray | Sequence[int],
    *,
    entity_col: str = ENTITY_COL,
    time_col: str = TIME_COL,
    label_horizon_days: int = 7,
    embargo_days: int = 7,
    require_entity_disjoint: bool = True,
    require_strict_temporal: bool = True,
) -> SplitAuditReport:
    """Assert zero entity leakage and strict '<' temporal purge + embargo invariant.

    Strict invariant:
        max(train_time) + label_horizon_days + embargo_days < min(eval_time)
    """
    tr = df.iloc[np.asarray(train_idx, dtype=int)]
    ev = df.iloc[np.asarray(eval_idx, dtype=int)]
    if tr.empty or ev.empty:
        raise ValueError("Both train and eval splits must be non-empty.")

    shared = len(set(tr[entity_col]) & set(ev[entity_col]))
    max_tr_time = int(tr[time_col].max())
    min_ev_time = int(ev[time_col].min())
    required_gap = int(label_horizon_days + embargo_days)
    actual_gap = min_ev_time - max_tr_time

    entity_ok = shared == 0
    temporal_ok = (max_tr_time + required_gap) < min_ev_time

    if require_entity_disjoint and not entity_ok:
        raise AssertionError(
            f"Entity leakage detected: {shared} entity ID(s) appear in both train and eval splits."
        )
    if require_strict_temporal and not temporal_ok:
        raise AssertionError(
            f"Strict temporal embargo violation: max_train_time ({max_tr_time}) + "
            f"horizon ({label_horizon_days}) + embargo ({embargo_days}) >= min_eval_time ({min_ev_time}). "
            "Strict '<' inequality is mandatory."
        )

    return SplitAuditReport(
        train_rows=len(tr),
        eval_rows=len(ev),
        shared_entities=shared,
        max_train_time=max_tr_time,
        min_eval_time=min_ev_time,
        required_gap_days=required_gap,
        actual_gap_days=actual_gap,
        entity_disjoint_ok=entity_ok,
        strict_temporal_ok=temporal_ok,
    )


class PurgedEmbargoedTimeSeriesSplit(BaseCrossValidator):
    """Walk-forward temporal CV enforcing strict max(train) + H + embargo < min(val) with zero entity overlap."""

    def __init__(
        self,
        n_splits: int = 4,
        label_horizon_days: int = 7,
        embargo_days: int = 7,
        min_train_rows: int = 80,
        enforce_entity_disjoint: bool = True,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if label_horizon_days < 0 or embargo_days < 0:
            raise ValueError("label_horizon_days and embargo_days must be non-negative.")
        self.n_splits = n_splits
        self.label_horizon_days = label_horizon_days
        self.embargo_days = embargo_days
        self.min_train_rows = min_train_rows
        self.enforce_entity_disjoint = enforce_entity_disjoint

    def get_n_splits(
        self, X: object = None, y: object = None, groups: object = None
    ) -> int:
        return self.n_splits

    def split(
        self,
        X: pd.DataFrame | np.ndarray,
        y: object = None,
        groups: Sequence[object] | np.ndarray | None = None,
        *,
        timestamps: Sequence[int] | np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if timestamps is None:
            if isinstance(X, pd.DataFrame) and TIME_COL in X.columns:
                time_arr = X[TIME_COL].to_numpy(dtype=int)
            else:
                raise ValueError(f"Provide `timestamps` or pass a DataFrame containing '{TIME_COL}'.")
        else:
            time_arr = np.asarray(timestamps, dtype=int)

        if groups is None and isinstance(X, pd.DataFrame) and ENTITY_COL in X.columns:
            group_arr: np.ndarray | None = X[ENTITY_COL].to_numpy()
        elif groups is not None:
            group_arr = np.asarray(groups)
        else:
            group_arr = None

        unique_times = np.sort(np.unique(time_arr))
        blocks = np.array_split(unique_times, self.n_splits + 2)
        margin = self.label_horizon_days + self.embargo_days

        yielded = 0
        for fold in range(self.n_splits):
            val_times = blocks[fold + 2]
            if len(val_times) == 0:
                continue
            min_val_t = int(val_times[0])
            max_val_t = int(val_times[-1])

            val_mask = (time_arr >= min_val_t) & (time_arr <= max_val_t)
            # Strict '<' purge + embargo boundary: train_time + horizon + embargo < min_val_time
            train_mask = (time_arr + margin) < min_val_t

            if self.enforce_entity_disjoint and group_arr is not None:
                val_entities = set(group_arr[val_mask])
                train_mask &= ~np.isin(group_arr, list(val_entities))

            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)
            if len(train_idx) >= self.min_train_rows and len(val_idx) > 0:
                yielded += 1
                yield train_idx, val_idx

        if yielded == 0:
            raise ValueError(
                "No valid purged/embargoed temporal folds could be constructed with current margin/min_train_rows."
            )


def build_stratified_group_cv(n_splits: int = 5, seed: int = 42) -> StratifiedGroupKFold:
    """Return a deterministic StratifiedGroupKFold splitter preventing repeated-entity leakage."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


@dataclass(frozen=True)
class LockedThreeWaySplit:
    """Three-way Train / Validation / Locked Future+Unseen-Entity Test split with audit reports."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_val_audit: SplitAuditReport
    train_val_vs_test_audit: SplitAuditReport


def build_locked_entity_temporal_split(
    df: pd.DataFrame,
    *,
    entity_col: str = ENTITY_COL,
    time_col: str = TIME_COL,
    target_col: str = TARGET_COL,
    label_horizon_days: int = 7,
    embargo_days: int = 7,
    test_time_cutoff: int = 205,
    seed: int = 42,
) -> LockedThreeWaySplit:
    """Construct Train / Validation / Locked Test split with zero entity overlap and strict future test embargo.

    1. Locked Test contains strictly future records (`time >= test_time_cutoff`) whose entities NEVER appear
       in Train or Validation (`max(train_val_time) + horizon + embargo < min(test_time)` AND 0 shared entities).
    2. Train and Validation are carved from the development pool via StratifiedGroupKFold (zero shared entities).
    """
    time_arr = df[time_col].to_numpy(dtype=int)
    entity_arr = df[entity_col].to_numpy()
    margin = label_horizon_days + embargo_days

    test_mask = time_arr >= test_time_cutoff
    test_entities = set(entity_arr[test_mask])

    dev_mask = ((time_arr + margin) < test_time_cutoff) & (~np.isin(entity_arr, list(test_entities)))
    dev_idx = np.flatnonzero(dev_mask)
    test_idx = np.flatnonzero(test_mask)

    dev_df = df.iloc[dev_idx]
    sgkf = build_stratified_group_cv(n_splits=4, seed=seed)
    tr_rel, val_rel = next(
        sgkf.split(dev_df, dev_df[target_col].to_numpy(dtype=int), dev_df[entity_col].to_numpy())
    )
    train_idx = dev_idx[tr_rel]
    val_idx = dev_idx[val_rel]

    train_val_audit = assert_leakage_free_split(
        df,
        train_idx,
        val_idx,
        entity_col=entity_col,
        time_col=time_col,
        label_horizon_days=0,
        embargo_days=0,
        require_entity_disjoint=True,
        require_strict_temporal=False,
    )
    train_val_vs_test_audit = assert_leakage_free_split(
        df,
        np.concatenate([train_idx, val_idx]),
        test_idx,
        entity_col=entity_col,
        time_col=time_col,
        label_horizon_days=label_horizon_days,
        embargo_days=embargo_days,
        require_entity_disjoint=True,
        require_strict_temporal=True,
    )

    return LockedThreeWaySplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_val_audit=train_val_audit,
        train_val_vs_test_audit=train_val_vs_test_audit,
    )
