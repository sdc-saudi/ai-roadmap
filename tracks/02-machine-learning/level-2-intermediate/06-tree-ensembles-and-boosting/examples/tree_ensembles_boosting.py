#!/usr/bin/env python3
"""Station 06: Exact 2nd-Order Newton-Raphson GBDT Core & Bagging vs Boosting Benchmark."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class GBDTNewtonConfig(BaseModel):
    """Validated hyperparameter contract for exact 2nd-order Newton-Raphson GBDT."""

    n_estimators: int = Field(default=30, ge=1, le=200)
    learning_rate: float = Field(default=0.18, gt=0.0, le=1.0)
    max_depth: int = Field(default=3, ge=1, le=6)
    reg_lambda: float = Field(default=1.0, gt=0.0)
    gamma: float = Field(default=0.05, ge=0.0)
    min_child_hessian: float = Field(default=1.0, gt=0.0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def binary_logloss_grad_hess(y_true: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1st- and 2nd-order derivatives of binary log-loss w.r.t. raw margin logits.

    g_i = p_i - y_i
    h_i = p_i * (1 - p_i)
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = sigmoid(logits)
    g = p - y
    h = np.maximum(p * (1.0 - p), 1e-12)
    return g, h


def exact_newton_leaf_weight(g: np.ndarray, h: np.ndarray, reg_lambda: float = 1.0) -> float:
    """Exact 2nd-order Newton-Raphson optimal leaf weight: w* = -G / (H + lambda)."""
    if reg_lambda <= 0.0:
        raise ValueError("reg_lambda must be strictly positive.")
    return float(-np.sum(g) / (np.sum(h) + reg_lambda))


def exact_split_gain(
    g_left: np.ndarray,
    h_left: np.ndarray,
    g_right: np.ndarray,
    h_right: np.ndarray,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
) -> float:
    """Exact regularized 2nd-order split gain:

    Gain = 0.5 * [G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - (G_L + G_R)^2 / (H_L + H_R + lambda)] - gamma
    """
    if reg_lambda <= 0.0 or gamma < 0.0:
        raise ValueError("reg_lambda must be > 0 and gamma must be >= 0.")
    gl, hl = float(np.sum(g_left)), float(np.sum(h_left))
    gr, hr = float(np.sum(g_right)), float(np.sum(h_right))
    g_tot, h_tot = gl + gr, hl + hr
    left_score = (gl * gl) / (hl + reg_lambda)
    right_score = (gr * gr) / (hr + reg_lambda)
    parent_score = (g_tot * g_tot) / (h_tot + reg_lambda)
    return float(0.5 * (left_score + right_score - parent_score) - gamma)


@dataclass
class NewtonTreeNode:
    """Single node inside an exact 2nd-order Newton regression tree."""

    feature: int | None = None
    threshold: float | None = None
    gain: float = 0.0
    weight: float = 0.0
    left: NewtonTreeNode | None = None
    right: NewtonTreeNode | None = None


@dataclass
class ExactNewtonTree:
    """Vectorized NumPy 2nd-order GBDT tree maximizing regularized Newton split gain."""

    max_depth: int = 3
    reg_lambda: float = 1.0
    gamma: float = 0.05
    min_child_hessian: float = 1.0
    root: NewtonTreeNode | None = None
    split_gains: list[float] = field(default_factory=list)

    def _find_best_split(
        self, X: np.ndarray, g: np.ndarray, h: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        if n_samples < 4:
            return None, None, 0.0

        g_total = float(np.sum(g))
        h_total = float(np.sum(h))
        parent_score = (g_total * g_total) / (h_total + self.reg_lambda)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            order = np.argsort(col, kind="mergesort")
            col_sorted = col[order]
            g_sorted = g[order]
            h_sorted = h[order]

            g_left = np.cumsum(g_sorted)[:-1]
            h_left = np.cumsum(h_sorted)[:-1]
            g_right = g_total - g_left
            h_right = h_total - h_left

            valid = (
                (col_sorted[:-1] < col_sorted[1:])
                & (h_left >= self.min_child_hessian)
                & (h_right >= self.min_child_hessian)
            )
            if not np.any(valid):
                continue

            gains = (
                0.5
                * (
                    (g_left * g_left) / (h_left + self.reg_lambda)
                    + (g_right * g_right) / (h_right + self.reg_lambda)
                    - parent_score
                )
                - self.gamma
            )
            gains = np.where(valid, gains, -np.inf)
            idx = int(np.argmax(gains))
            cand_gain = float(gains[idx])
            if cand_gain > best_gain + 1e-12:
                best_gain = cand_gain
                best_feat = feat_idx
                best_thresh = float(0.5 * (col_sorted[idx] + col_sorted[idx + 1]))

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int) -> NewtonTreeNode:
        leaf_weight = exact_newton_leaf_weight(g, h, self.reg_lambda)
        if depth >= self.max_depth or len(g) < 4:
            return NewtonTreeNode(weight=leaf_weight)

        feat, thresh, gain = self._find_best_split(X, g, h)
        if feat is None or thresh is None or gain <= 0.0:
            return NewtonTreeNode(weight=leaf_weight)

        self.split_gains.append(gain)
        mask = X[:, feat] <= thresh
        return NewtonTreeNode(
            feature=feat,
            threshold=thresh,
            gain=gain,
            weight=leaf_weight,
            left=self._build(X[mask], g[mask], h[mask], depth + 1),
            right=self._build(X[~mask], g[~mask], h[~mask], depth + 1),
        )

    def fit(self, X: np.ndarray, g: np.ndarray, h: np.ndarray) -> ExactNewtonTree:
        self.split_gains = []
        self.root = self._build(np.asarray(X, dtype=np.float64), g, h, depth=0)
        return self

    def _predict_recursive(self, node: NewtonTreeNode, X: np.ndarray) -> np.ndarray:
        if node.feature is None or node.threshold is None or node.left is None or node.right is None:
            return np.full(X.shape[0], node.weight, dtype=np.float64)
        out = np.empty(X.shape[0], dtype=np.float64)
        mask = X[:, node.feature] <= node.threshold
        if np.any(mask):
            out[mask] = self._predict_recursive(node.left, X[mask])
        if np.any(~mask):
            out[~mask] = self._predict_recursive(node.right, X[~mask])
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        return self._predict_recursive(self.root, np.asarray(X, dtype=np.float64))


class ExactNewtonGBDT:
    """Compact 2nd-order Taylor / Newton-Raphson binary GBDT classifier."""

    def __init__(self, config: GBDTNewtonConfig | None = None) -> None:
        self.config = config or GBDTNewtonConfig()
        self.base_margin: float = 0.0
        self.trees: list[ExactNewtonTree] = []
        self.train_logloss_history: list[float] = []
        self.val_logloss_history: list[float] = []
        self.root_split_gains: list[float] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> ExactNewtonGBDT:
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64)
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        self.base_margin = float(np.log(p0 / (1.0 - p0)))

        tr_logits = np.full(len(y_tr), self.base_margin, dtype=np.float64)
        va_logits = (
            np.full(len(y_val), self.base_margin, dtype=np.float64)
            if X_val is not None and y_val is not None
            else None
        )
        X_va = np.asarray(X_val, dtype=np.float64) if X_val is not None else None
        y_va = np.asarray(y_val, dtype=np.int64) if y_val is not None else None

        self.trees = []
        self.train_logloss_history = [float(log_loss(y_tr, sigmoid(tr_logits)))]
        self.val_logloss_history = (
            [float(log_loss(y_va, sigmoid(va_logits)))]
            if y_va is not None and va_logits is not None
            else []
        )
        self.root_split_gains = []

        for _ in range(self.config.n_estimators):
            g, h = binary_logloss_grad_hess(y_tr, tr_logits)
            tree = ExactNewtonTree(
                max_depth=self.config.max_depth,
                reg_lambda=self.config.reg_lambda,
                gamma=self.config.gamma,
                min_child_hessian=self.config.min_child_hessian,
            ).fit(X_tr, g, h)
            tr_logits = tr_logits + self.config.learning_rate * tree.predict(X_tr)
            self.trees.append(tree)
            self.train_logloss_history.append(float(log_loss(y_tr, sigmoid(tr_logits))))
            self.root_split_gains.append(float(tree.root.gain if tree.root is not None else 0.0))

            if X_va is not None and y_va is not None and va_logits is not None:
                va_logits = va_logits + self.config.learning_rate * tree.predict(X_va)
                self.val_logloss_history.append(float(log_loss(y_va, sigmoid(va_logits))))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        logits = np.full(X_arr.shape[0], self.base_margin, dtype=np.float64)
        for tree in self.trees:
            logits = logits + self.config.learning_rate * tree.predict(X_arr)
        p1 = sigmoid(logits)
        return np.column_stack([1.0 - p1, p1])


def make_nonlinear_tabular_dataset(
    n_samples: int = 1500, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate realistic nonlinear tabular risk dataset (~1,500 rows) with interactions and label noise."""
    rng = np.random.default_rng(seed)
    x_util = rng.normal(0.0, 1.0, n_samples)
    x_tenure = rng.normal(0.0, 1.0, n_samples)
    x_velocity = rng.normal(0.0, 1.0, n_samples)
    x_ratio = rng.normal(0.0, 1.0, n_samples)
    x_volatility = rng.normal(0.0, 1.0, n_samples)
    x_noise_1 = rng.normal(0.0, 1.0, n_samples)
    x_noise_2 = rng.normal(0.0, 1.0, n_samples)
    x_noise_3 = rng.normal(0.0, 1.0, n_samples)

    # Rich nonlinear interactions + threshold cliffs where ensembles beat single trees
    signal = (
        1.55 * (x_util * x_tenure)
        + 1.20 * np.sin(1.4 * x_velocity)
        + 1.35 * ((x_ratio > 0.65) & (x_volatility > -0.2)).astype(float)
        - 1.15 * ((x_util < -0.5) & (x_ratio < 0.0)).astype(float)
        + 0.65 * (x_volatility**2 - 1.0)
        + 0.50 * x_util
        - 0.45 * x_tenure
        + rng.normal(0.0, 0.95, n_samples)
    )
    probs = sigmoid(signal - 0.15)
    y = (rng.uniform(0.0, 1.0, n_samples) < probs).astype(np.int64)

    df = pd.DataFrame(
        {
            "credit_utilization": x_util,
            "account_tenure": x_tenure,
            "tx_velocity": x_velocity,
            "debt_income_ratio": x_ratio,
            "spend_volatility": x_volatility,
            "noise_1": x_noise_1,
            "noise_2": x_noise_2,
            "noise_3": x_noise_3,
        }
    )
    return df, y


def run_tree_ensembles_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run exact 2nd-order Newton GBDT core + Bagging vs Boosting staged learning curves."""
    X_df, y = make_nonlinear_tabular_dataset(n_samples=1500, seed=seed)
    X_tr_val, X_te, y_tr_val, y_te = train_test_split(
        X_df, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr_val, y_tr_val, test_size=0.25, stratify=y_tr_val, random_state=seed
    )

    # 1) Exact 2nd-order Taylor / Newton-Raphson GBDT from scratch
    newton_cfg = GBDTNewtonConfig(
        n_estimators=25, learning_rate=0.18, max_depth=3, reg_lambda=2.0, gamma=0.05, min_child_hessian=2.0
    )
    newton_gbdt = ExactNewtonGBDT(config=newton_cfg).fit(X_tr.to_numpy(), y_tr, X_va.to_numpy(), y_va)
    newton_te_p = newton_gbdt.predict_proba(X_te.to_numpy())[:, 1]

    # 2) High-variance baseline: unconstrained single decision tree
    single_tree = DecisionTreeClassifier(max_depth=14, random_state=seed).fit(X_tr, y_tr)
    st_te_p = single_tree.predict_proba(X_te)[:, 1]

    # 3) Variance-reducing Bagging: RandomForest staged learning curve (warm_start)
    rf_steps = [10, 25, 50, 80, 120, 160, 200]
    rf_train_ll: list[float] = []
    rf_val_ll: list[float] = []
    rf_model = RandomForestClassifier(
        n_estimators=rf_steps[0],
        max_depth=10,
        max_features="sqrt",
        min_samples_leaf=3,
        warm_start=True,
        n_jobs=1,
        random_state=seed,
    )
    for n_est in rf_steps:
        rf_model.set_params(n_estimators=n_est)
        rf_model.fit(X_tr, y_tr)
        rf_train_ll.append(float(log_loss(y_tr, rf_model.predict_proba(X_tr)[:, 1])))
        rf_val_ll.append(float(log_loss(y_va, rf_model.predict_proba(X_va)[:, 1])))
    rf_te_p = rf_model.predict_proba(X_te)[:, 1]

    # 4) Bias-reducing Histogram GBDT (scikit-learn)
    hgb_model = HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=seed,
    ).fit(X_tr, y_tr)
    hgb_train_ll = [float(log_loss(y_tr, p[:, 1])) for p in hgb_model.staged_predict_proba(X_tr)]
    hgb_val_ll = [float(log_loss(y_va, p[:, 1])) for p in hgb_model.staged_predict_proba(X_va)]
    hgb_te_p = hgb_model.predict_proba(X_te)[:, 1]

    # 5) LightGBM unstopped (deliberately pushes into overfitting tail) vs early_stopping
    lgb_params = {
        "n_estimators": 260,
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_child_samples": 12,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": 1,
        "verbose": -1,
    }
    lgb_eval_args: dict[str, Any]
    lgb_es_eval_args: dict[str, Any]
    if "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters:
        lgb_eval_args = {"eval_X": (X_tr, X_va), "eval_y": (y_tr, y_va)}
        lgb_es_eval_args = {"eval_X": X_va, "eval_y": y_va}
    else:
        lgb_eval_args = {"eval_set": [(X_tr, y_tr), (X_va, y_va)]}
        lgb_es_eval_args = {"eval_set": [(X_va, y_va)]}

    lgb_full = lgb.LGBMClassifier(**lgb_params)
    lgb_full.fit(
        X_tr,
        y_tr,
        **lgb_eval_args,
        eval_names=["train", "val"],
        eval_metric="binary_logloss",
    )
    lgb_train_curve = [float(v) for v in lgb_full.evals_result_["train"]["binary_logloss"]]
    lgb_val_curve = [float(v) for v in lgb_full.evals_result_["val"]["binary_logloss"]]
    lgb_full_te_p = lgb_full.predict_proba(X_te)[:, 1]

    lgb_es = lgb.LGBMClassifier(**lgb_params)
    lgb_es.fit(
        X_tr,
        y_tr,
        **lgb_es_eval_args,
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    lgb_es_te_p = lgb_es.predict_proba(X_te)[:, 1]

    def _summarize(probs: np.ndarray) -> dict[str, float]:
        return {
            "log_loss": float(log_loss(y_te, np.clip(probs, 1e-6, 1.0 - 1e-6))),
            "roc_auc": float(roc_auc_score(y_te, probs)),
            "pr_auc": float(average_precision_score(y_te, probs)),
        }

    return {
        "n_samples": len(X_df),
        "split_sizes": {"train": len(X_tr), "val": len(X_va), "test": len(X_te)},
        "newton_core": {
            "config": newton_cfg.model_dump(),
            "train_logloss_history": newton_gbdt.train_logloss_history,
            "val_logloss_history": newton_gbdt.val_logloss_history,
            "root_split_gains": newton_gbdt.root_split_gains,
            "test_metrics": _summarize(newton_te_p),
        },
        "test_metrics": {
            "single_tree_deep": _summarize(st_te_p),
            "exact_newton_gbdt": _summarize(newton_te_p),
            "random_forest": _summarize(rf_te_p),
            "hist_gradient_boosting": _summarize(hgb_te_p),
            "lightgbm_unstopped": _summarize(lgb_full_te_p),
            "lightgbm_early_stopped": _summarize(lgb_es_te_p),
        },
        "curves": {
            "rf_steps": rf_steps,
            "rf_train_logloss": rf_train_ll,
            "rf_val_logloss": rf_val_ll,
            "hgb_train_logloss": hgb_train_ll,
            "hgb_val_logloss": hgb_val_ll,
            "lgb_train_logloss": lgb_train_curve,
            "lgb_val_logloss": lgb_val_curve,
            "lgb_best_iteration": int(lgb_es.best_iteration_),
            "lgb_total_iterations": int(lgb_params["n_estimators"]),
        },
    }


def build_tree_ensembles_figure(
    results: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Build 2-panel diagnostic figure: Newton GBDT convergence + Bagging vs Boosting curves."""
    fig, (ax_newton, ax_curves) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=dpi)

    # Panel 1: Exact 2nd-order Newton-Raphson GBDT convergence
    nc = results["newton_core"]
    rounds = np.arange(len(nc["train_logloss_history"]))
    ax_newton.plot(rounds, nc["train_logloss_history"], color="#0B6E4F", lw=2.2, label="Newton GBDT Train LogLoss")
    ax_newton.plot(rounds, nc["val_logloss_history"], color="#D97706", lw=2.2, ls="--", label="Newton GBDT Val LogLoss")
    first_gain = nc["root_split_gains"][0]
    ax_newton.annotate(
        f"Tree 1 Root Gain = {first_gain:.1f}",
        xy=(1, nc["val_logloss_history"][1]),
        xytext=(5.5, nc["val_logloss_history"][0] - 0.01),
        arrowprops={"arrowstyle": "->", "color": "#1E293B", "lw": 1.1},
        fontsize=9,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F8FAFC", "ec": "#CBD5E1"},
    )
    ax_newton.set_title("Exact 2nd-Order Newton GBDT Convergence", fontsize=11, fontweight="bold")
    ax_newton.set_xlabel("Boosting Round (Newton Tree Steps)")
    ax_newton.set_ylabel("Binary Log-Loss")
    ax_newton.grid(True, alpha=0.25)
    ax_newton.legend(frameon=False, fontsize=8.5)

    # Panel 2: Bagging (RandomForest) vs Boosting (HistGB & LightGBM) with early stopping marker
    c = results["curves"]
    lgb_x = np.arange(1, len(c["lgb_val_logloss"]) + 1)
    hgb_x = np.arange(1, len(c["hgb_val_logloss"]) + 1)
    ax_curves.plot(lgb_x, c["lgb_train_logloss"], color="#0F766E", lw=1.6, alpha=0.55, label="LightGBM Train")
    ax_curves.plot(lgb_x, c["lgb_val_logloss"], color="#0F766E", lw=2.3, label="LightGBM Val (Overfits Tail)")
    ax_curves.plot(hgb_x, c["hgb_val_logloss"], color="#2563EB", lw=2.0, ls="-.", label="HistGB Val")
    ax_curves.plot(
        c["rf_steps"], c["rf_val_logloss"], color="#7C3AED", lw=2.1, marker="o", ms=4.5, label="RandomForest Val (Bagging)"
    )

    best_it = c["lgb_best_iteration"]
    best_val = c["lgb_val_logloss"][best_it - 1]
    ax_curves.axvline(best_it, color="#DC2626", lw=1.8, ls=":", label=f"LGBM early_stopping (iter={best_it})")
    ax_curves.scatter([best_it], [best_val], color="#DC2626", s=55, zorder=5)
    ax_curves.set_title("Bagging vs Boosting Learning Curves & Early Stopping", fontsize=11, fontweight="bold")
    ax_curves.set_xlabel("Trees / Boosting Iterations")
    ax_curves.set_ylabel("Binary Log-Loss")
    ax_curves.grid(True, alpha=0.25)
    ax_curves.legend(frameon=False, fontsize=8.0, loc="upper right")

    for ax in (ax_newton, ax_curves):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_newton, ax_curves)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 06: Tree Ensembles & 2nd-Order Newton GBDT Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args(argv)

    results = run_tree_ensembles_benchmark(seed=args.seed)
    print(f"Dataset: {results['n_samples']} rows | Splits: {results['split_sizes']}")
    print("Test Set Metrics (Binary Log-Loss / ROC-AUC / PR-AUC):")
    for name, m in results["test_metrics"].items():
        print(
            f"  {name:24s} -> LogLoss={m['log_loss']:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}"
        )
    c = results["curves"]
    print(
        f"LightGBM early_stopping stopped at iter {c['lgb_best_iteration']} / {c['lgb_total_iterations']} "
        f"(val logloss {c['lgb_val_logloss'][c['lgb_best_iteration'] - 1]:.4f} vs final {c['lgb_val_logloss'][-1]:.4f})"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_tree_ensembles_figure(results, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
