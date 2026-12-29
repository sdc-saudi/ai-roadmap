#!/usr/bin/env python3
"""Station 02 Lab: Leakage-Safe Splitting, PurgedEmbargoedTimeSeriesSplit, and Preprocessing Leakage Proof."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    BaseCrossValidator,
    GroupKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS: tuple[str, ...] = (
    "entity_spend_fingerprint",
    "entity_session_fingerprint",
    "tx_amount_log",
    "velocity_7d",
    "device_risk_score",
    "account_age_days",
)
ENTITY_COL = "entity_id"
TIME_COL = "event_day"
TARGET_COL = "is_default"


class SplitAuditReport(BaseModel):
    """Structured audit summary verifying group disjointness and strict temporal embargo invariants."""

    model_config = ConfigDict(frozen=True)

    train_size: int = Field(gt=0)
    val_size: int = Field(gt=0)
    shared_entities: int = Field(ge=0)
    max_train_time: int
    min_val_time: int
    temporal_gap_days: int
    embargo_days: int = Field(ge=0)
    label_horizon_days: int = Field(ge=0)
    strict_temporal_passed: bool
    group_disjoint_passed: bool


def assert_strict_split_invariants(
    df: pd.DataFrame,
    train_idx: np.ndarray | Sequence[int],
    val_idx: np.ndarray | Sequence[int],
    *,
    group_col: str = ENTITY_COL,
    time_col: str = TIME_COL,
    embargo_days: int = 0,
    label_horizon_days: int = 0,
    check_groups: bool = False,
    check_time: bool = True,
) -> SplitAuditReport:
    """Enforce strict group-disjoint and strict '<' temporal + purge + embargo invariants.

    Strict temporal invariant (fixes legacy '<=' same-timestamp overlap bug):
        max(train_time) + label_horizon_days + embargo_days < min(val_time)
    """
    tr = df.iloc[np.asarray(train_idx, dtype=int)]
    va = df.iloc[np.asarray(val_idx, dtype=int)]
    if tr.empty or va.empty:
        raise ValueError("Both train and val splits must be non-empty.")

    shared_entities = len(set(tr[group_col]) & set(va[group_col]))
    max_train_time = int(tr[time_col].max())
    min_val_time = int(va[time_col].min())
    gap = min_val_time - max_train_time
    required_margin = label_horizon_days + embargo_days
    strict_temporal_ok = (max_train_time + required_margin) < min_val_time
    group_disjoint_ok = shared_entities == 0

    if check_groups and not group_disjoint_ok:
        raise AssertionError(
            f"Group leakage detected: {shared_entities} shared entity ID(s) across train and val."
        )
    if check_time and not strict_temporal_ok:
        raise AssertionError(
            f"Strict temporal/embargo violation: max_train_time ({max_train_time}) + "
            f"label_horizon ({label_horizon_days}) + embargo ({embargo_days}) "
            f">= min_val_time ({min_val_time}). Strict '<' required."
        )

    return SplitAuditReport(
        train_size=len(tr),
        val_size=len(va),
        shared_entities=shared_entities,
        max_train_time=max_train_time,
        min_val_time=min_val_time,
        temporal_gap_days=gap,
        embargo_days=embargo_days,
        label_horizon_days=label_horizon_days,
        strict_temporal_passed=strict_temporal_ok,
        group_disjoint_passed=group_disjoint_ok,
    )


class PurgedEmbargoedTimeSeriesSplit(BaseCrossValidator):
    """Walk-forward time-series splitter enforcing strict purge (label horizon) + embargo gap.

    For every fold:
      - Validation spans a contiguous block of unique sorted timestamps [val_start, val_end].
      - Training contains ONLY rows whose event time satisfies:
            t_train + label_horizon_days + embargo_days < val_start
        guaranteeing zero same-day overlap, zero multi-day label leakage, and a strict embargo gap.
    """

    def __init__(
        self,
        n_splits: int = 5,
        label_horizon_days: int = 5,
        embargo_days: int = 3,
        time_col: str = TIME_COL,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if label_horizon_days < 0 or embargo_days < 0:
            raise ValueError("label_horizon_days and embargo_days must be non-negative.")
        self.n_splits = n_splits
        self.label_horizon_days = label_horizon_days
        self.embargo_days = embargo_days
        self.time_col = time_col

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _extract_times(self, X: Any, times: np.ndarray | None = None) -> np.ndarray:
        if times is not None:
            return np.asarray(times, dtype=int)
        if isinstance(X, pd.DataFrame) and self.time_col in X.columns:
            return X[self.time_col].to_numpy(dtype=int)
        raise ValueError(
            f"Pass a DataFrame containing '{self.time_col}' or pass explicit times array to split_with_times()."
        )

    def _iter_test_indices(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator[np.ndarray]:
        raise NotImplementedError("Use split() directly.")

    def split_with_metadata(
        self,
        X: Any,
        times: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Return fold indices along with exact timeline boundaries for auditing and visualization."""
        t_arr = self._extract_times(X, times)
        unique_days = np.sort(np.unique(t_arr))
        n_days = len(unique_days)
        n_blocks = self.n_splits + 2
        if n_days < n_blocks:
            raise ValueError(f"Not enough unique timestamps ({n_days}) for {self.n_splits} folds.")

        block_edges = np.linspace(0, n_days, n_blocks + 1, dtype=int)
        folds: list[dict[str, Any]] = []
        margin = self.label_horizon_days + self.embargo_days

        for fold_idx in range(self.n_splits):
            val_day_start_idx = block_edges[fold_idx + 2]
            val_day_end_idx = block_edges[fold_idx + 3] - 1
            val_start = int(unique_days[val_day_start_idx])
            val_end = int(unique_days[val_day_end_idx])

            # Strict '<' invariant: t_train + label_horizon_days + embargo_days < val_start
            max_allowed_train_day = val_start - margin - 1
            train_mask = t_arr <= max_allowed_train_day
            purge_mask = (t_arr > max_allowed_train_day) & (t_arr < val_start)
            val_mask = (t_arr >= val_start) & (t_arr <= val_end)

            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)
            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    f"Fold {fold_idx} produced an empty split under margin={margin} days. "
                    "Reduce embargo/horizon or expand time span."
                )

            folds.append(
                {
                    "fold": fold_idx + 1,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "purged_count": int(np.sum(purge_mask)),
                    "train_start": int(t_arr[train_idx].min()),
                    "train_end": int(t_arr[train_idx].max()),
                    "val_start": val_start,
                    "val_end": val_end,
                    "label_horizon_days": self.label_horizon_days,
                    "embargo_days": self.embargo_days,
                }
            )
        return folds

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Any = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for meta in self.split_with_metadata(X):
            yield meta["train_idx"], meta["val_idx"]


def generate_temporal_entity_dataset(
    n_entities: int = 120,
    events_per_entity: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 1,200 multi-entity temporal events with entity-level signatures and temporal drift."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for eid in range(n_entities):
        entity_name = f"cust_{eid:03d}"
        # Strong persistent entity fingerprint + latent entity risk
        entity_spend_fp = rng.normal(0.0, 2.5)
        entity_session_fp = rng.normal(0.0, 2.5)
        # High-frequency entity-specific pattern that tree models memorize when the same entity leaks across folds
        entity_latent_risk = (
            2.4 * np.sin(2.1 * entity_spend_fp + 0.7 * entity_session_fp)
            + 2.1 * np.cos(1.8 * entity_session_fp - 0.5 * entity_spend_fp)
        )
        base_age = rng.uniform(30.0, 900.0)
        # Spread each entity's events over 180 days
        event_days = np.sort(rng.integers(0, 180, size=events_per_entity))

        for day in event_days:
            day_int = int(day)
            # Temporal drift: later regimes shift risk upward and invert part of the historical pattern
            drift_phase = day_int / 180.0
            tx_amount_log = rng.normal(4.8 + 0.8 * drift_phase, 0.85)
            velocity_7d = rng.poisson(lam=2.0 + 1.5 * drift_phase)
            device_risk_score = np.clip(rng.beta(2.0, 5.0) + 0.15 * drift_phase, 0.0, 1.0)

            generalizable_signal = (
                0.75 * (tx_amount_log - 5.0)
                + 0.35 * (velocity_7d - 2.5)
                + 2.1 * (device_risk_score - 0.35)
                - 0.0012 * base_age
            )
            regime_shift = 0.65 * drift_phase - 1.35 * (drift_phase**2) * (tx_amount_log - 5.0)
            logit = -0.95 + entity_latent_risk + generalizable_signal + regime_shift + rng.normal(0.0, 0.45)
            prob = 1.0 / (1.0 + np.exp(-logit))
            label = int(rng.random() < prob)

            rows.append(
                {
                    ENTITY_COL: entity_name,
                    TIME_COL: day_int,
                    "entity_spend_fingerprint": round(float(entity_spend_fp + rng.normal(0.0, 0.04)), 4),
                    "entity_session_fingerprint": round(float(entity_session_fp + rng.normal(0.0, 0.04)), 4),
                    "tx_amount_log": round(float(tx_amount_log), 4),
                    "velocity_7d": float(velocity_7d),
                    "device_risk_score": round(float(device_risk_score), 4),
                    "account_age_days": round(float(base_age + day_int), 1),
                    TARGET_COL: label,
                }
            )

    df = pd.DataFrame(rows).sort_values([TIME_COL, ENTITY_COL], kind="mergesort").reset_index(drop=True)
    return df


def _eval_cv_strategy(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> dict[str, Any]:
    X = df[list(FEATURE_COLS)]
    y = df[TARGET_COL].to_numpy(dtype=int)

    roc_scores: list[float] = []
    pr_scores: list[float] = []
    overlaps: list[int] = []
    val_pos_rates: list[float] = []
    min_time_gaps: list[int] = []

    for tr_idx, va_idx in splits:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=60,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        roc_scores.append(float(roc_auc_score(y[va_idx], probs)))
        pr_scores.append(float(average_precision_score(y[va_idx], probs)))
        overlaps.append(len(set(df.iloc[tr_idx][ENTITY_COL]) & set(df.iloc[va_idx][ENTITY_COL])))
        val_pos_rates.append(float(y[va_idx].mean()))
        min_time_gaps.append(int(df.iloc[va_idx][TIME_COL].min() - df.iloc[tr_idx][TIME_COL].max()))

    return {
        "roc_auc_mean": float(np.mean(roc_scores)),
        "roc_auc_std": float(np.std(roc_scores)),
        "pr_auc_mean": float(np.mean(pr_scores)),
        "mean_entity_overlap": float(np.mean(overlaps)),
        "max_entity_overlap": int(np.max(overlaps)),
        "val_pos_rate_std": float(np.std(val_pos_rates)),
        "min_temporal_gap": int(np.min(min_time_gaps)),
    }


def benchmark_preprocessing_leakage(seed: int = 42) -> dict[str, float]:
    """Quantitatively prove preprocessing fit-before-split leakage vs leak-free Pipeline.

    Part 1: High-dimensional null dataset (y independent of X) where fitting StandardScaler +
    SelectKBest on X_all before StratifiedKFold inflates ROC-AUC well above 0.50 chance!
    Part 2: Temporal StandardScaler().fit(X_all) vs train-only fit showing test-mean drift leakage.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = 320, 600
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    y_noise = rng.integers(0, 2, size=n_samples)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Leaky: fit StandardScaler + SelectKBest on ALL rows BEFORE CV split!
    X_all_scaled = StandardScaler().fit_transform(X_noise)
    X_all_selected = SelectKBest(f_classif, k=20).fit_transform(X_all_scaled, y_noise)
    leaky_cv_auc = float(
        cross_val_score(
            LogisticRegression(max_iter=500, random_state=seed),
            X_all_selected,
            y_noise,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        ).mean()
    )

    # Leak-free: fit StandardScaler + SelectKBest strictly INSIDE each fold via Pipeline
    safe_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("select", SelectKBest(f_classif, k=20)),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    safe_cv_auc = float(
        cross_val_score(
            safe_pipe,
            X_noise,
            y_noise,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        ).mean()
    )

    # Part 2: Pure StandardScaler().fit(X_all) vs train-only scaler on shifted future regime
    x_train_regime = rng.normal(10.0, 2.0, size=(300, 1))
    x_future_regime = rng.normal(24.0, 4.0, size=(150, 1))
    x_combined = np.vstack([x_train_regime, x_future_regime])

    leaky_scaler = StandardScaler().fit(x_combined)
    safe_scaler = StandardScaler().fit(x_train_regime)
    leaky_future_mean = float(leaky_scaler.transform(x_future_regime).mean())
    safe_future_mean = float(safe_scaler.transform(x_future_regime).mean())

    return {
        "leaky_pre_split_cv_auc": leaky_cv_auc,
        "safe_pipeline_cv_auc": safe_cv_auc,
        "auc_inflation_gap": float(leaky_cv_auc - safe_cv_auc),
        "leaky_scaler_future_z_mean": leaky_future_mean,
        "safe_scaler_future_z_mean": safe_future_mean,
        "scaler_mean_distortion": float(abs(safe_future_mean - leaky_future_mean)),
    }


def run_splitter_benchmark(df: pd.DataFrame | None = None, seed: int = 42) -> dict[str, Any]:
    """Run all 5 scikit-learn / custom CV splitters + preprocessing leakage proof."""
    data = df if df is not None else generate_temporal_entity_dataset(n_entities=120, events_per_entity=10, seed=seed)
    X = data[list(FEATURE_COLS)]
    y = data[TARGET_COL].to_numpy(dtype=int)
    groups = data[ENTITY_COL].to_numpy()

    skf_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y))
    gkf_splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    sgkf_splits = list(StratifiedGroupKFold(n_splits=5).split(X, y, groups))
    tss_splits = list(TimeSeriesSplit(n_splits=5).split(X))

    purged_cv = PurgedEmbargoedTimeSeriesSplit(n_splits=5, label_horizon_days=5, embargo_days=3)
    purged_meta = purged_cv.split_with_metadata(data)
    purged_splits = [(m["train_idx"], m["val_idx"]) for m in purged_meta]

    # Audit every Group / StratifiedGroup / Purged fold strictly
    for tr_idx, va_idx in sgkf_splits:
        assert_strict_split_invariants(data, tr_idx, va_idx, check_groups=True, check_time=False)
    for tr_idx, va_idx in purged_splits:
        assert_strict_split_invariants(
            data,
            tr_idx,
            va_idx,
            embargo_days=3,
            label_horizon_days=5,
            check_groups=False,
            check_time=True,
        )

    strategies = {
        "StratifiedKFold (Leaky)": _eval_cv_strategy(data, skf_splits, seed=seed),
        "GroupKFold": _eval_cv_strategy(data, gkf_splits, seed=seed),
        "StratifiedGroupKFold": _eval_cv_strategy(data, sgkf_splits, seed=seed),
        "TimeSeriesSplit (Raw)": _eval_cv_strategy(data, tss_splits, seed=seed),
        "PurgedEmbargoedTS": _eval_cv_strategy(data, purged_splits, seed=seed),
    }

    prep_leak = benchmark_preprocessing_leakage(seed=seed)

    return {
        "n_rows": len(data),
        "n_entities": int(data[ENTITY_COL].nunique()),
        "strategies": strategies,
        "purged_folds_meta": [
            {k: v for k, v in m.items() if k not in {"train_idx", "val_idx"}} for m in purged_meta
        ],
        "preprocessing_leakage": prep_leak,
    }


def build_splits_diagnostic_figure(
    results: dict[str, Any],
    dpi: int = 110,
) -> tuple[Any, tuple[Any, Any]]:
    """Build 2-panel plot: (1) Purged/Embargoed TS timeline, (2) Splitter & Preprocessing leakage gaps."""
    import matplotlib.pyplot as plt

    fig, (ax_tl, ax_gap) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=dpi)

    # Panel 1: Purged & Embargoed Time-Series CV Timeline
    folds = results["purged_folds_meta"]
    for idx, f in enumerate(folds):
        y_pos = len(folds) - idx
        tr_start, tr_end = f["train_start"], f["train_end"]
        val_start, val_end = f["val_start"], f["val_end"]
        purge_end = tr_end + f["label_horizon_days"]

        ax_tl.barh(y_pos, tr_end - tr_start, left=tr_start, height=0.55, color="#2563eb", label="Train Window" if idx == 0 else "")
        ax_tl.barh(
            y_pos,
            max(purge_end - tr_end, 1),
            left=tr_end,
            height=0.55,
            color="#f59e0b",
            label=f"Purge Horizon ({f['label_horizon_days']}d)" if idx == 0 else "",
        )
        ax_tl.barh(
            y_pos,
            max(val_start - purge_end, 1),
            left=purge_end,
            height=0.55,
            color="#dc2626",
            label=f"Embargo Gap ({f['embargo_days']}d+)" if idx == 0 else "",
        )
        ax_tl.barh(y_pos, max(val_end - val_start, 1), left=val_start, height=0.55, color="#16a34a", label="Validation" if idx == 0 else "")

    ax_tl.set_yticks(range(1, len(folds) + 1))
    ax_tl.set_yticklabels([f"Fold {len(folds) - i + 1}" for i in range(1, len(folds) + 1)])
    ax_tl.set_xlabel("Event Timeline (Days)")
    ax_tl.set_title("PurgedEmbargoedTimeSeriesSplit Timeline", fontweight="bold")
    ax_tl.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)

    # Panel 2: ROC-AUC across Splitters + Preprocessing Fit-Before-Split Leakage
    strat = results["strategies"]
    prep = results["preprocessing_leakage"]
    labels = [
        "StratifiedKF\n(Entity Leak)",
        "GroupKF\n(0 Overlap)",
        "StratGroupKF\n(Balanced)",
        "TimeSeries\n(Raw)",
        "Purged+Emb.\nTS Split",
        "Pre-Split\nPrep Leak",
        "Safe\nPipeline",
    ]
    values = [
        strat["StratifiedKFold (Leaky)"]["roc_auc_mean"],
        strat["GroupKFold"]["roc_auc_mean"],
        strat["StratifiedGroupKFold"]["roc_auc_mean"],
        strat["TimeSeriesSplit (Raw)"]["roc_auc_mean"],
        strat["PurgedEmbargoedTS"]["roc_auc_mean"],
        prep["leaky_pre_split_cv_auc"],
        prep["safe_pipeline_cv_auc"],
    ]
    colors = ["#dc2626", "#2563eb", "#1d4ed8", "#f59e0b", "#16a34a", "#b91c1c", "#0f766e"]

    x = np.arange(len(labels))
    bars = ax_gap.bar(x, values, width=0.62, color=colors, alpha=0.90)
    ax_gap.axhline(0.50, color="#64748b", linestyle="--", linewidth=1.1, label="Random Chance (0.50)")
    ax_gap.axvline(4.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(labels, fontsize=8.0)
    ax_gap.set_ylim(0.35, 1.05)
    ax_gap.set_ylabel("Cross-Validation ROC-AUC")
    ax_gap.set_title("Entity Memorization & Preprocessing Leakage Gaps", fontweight="bold")
    ax_gap.legend(loc="upper right", frameon=False, fontsize=8.2)
    ax_gap.spines["top"].set_visible(False)
    ax_gap.spines["right"].set_visible(False)

    for bar, val in zip(bars, values, strict=True):
        ax_gap.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2)

    fig.tight_layout()
    return fig, (ax_tl, ax_gap)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 02: Dataset Splits & Data Leakage Lab.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path.")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported figure.")
    args = parser.parse_args(argv)

    results = run_splitter_benchmark(seed=args.seed)
    print(f"Dataset: {results['n_rows']} events across {results['n_entities']} entities")
    print(f"\n{'Splitter Strategy':<26} | {'ROC-AUC':>8} | {'PR-AUC':>7} | {'MaxOverlap':>10} | {'MinGap(d)':>9}")
    print("-" * 72)
    for name, m in results["strategies"].items():
        print(
            f"{name:<26} | {m['roc_auc_mean']:>8.4f} | {m['pr_auc_mean']:>7.4f} | "
            f"{m['max_entity_overlap']:>10d} | {m['min_temporal_gap']:>9d}"
        )

    prep = results["preprocessing_leakage"]
    print(
        f"\nPreprocessing Fit-Before-Split Proof (Null Data): "
        f"Leaky AUC={prep['leaky_pre_split_cv_auc']:.4f} vs Safe Pipeline AUC={prep['safe_pipeline_cv_auc']:.4f} "
        f"(inflation=+{prep['auc_inflation_gap']:.4f})"
    )

    if args.out is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, _axes = build_splits_diagnostic_figure(results, dpi=args.dpi)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
