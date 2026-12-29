#!/usr/bin/env python3
"""Station 04 Lab: Regularized Linear/Logistic GD with Finite-Difference Gradcheck,
Lasso Sparsity Path, ElasticNet, Multiclass Softmax LogisticRegression, and Heteroscedasticity Diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRUE_SIGNAL_COEFFS = np.array([4.2, 3.1, 2.4, 1.8, -1.5], dtype=float)
N_SIGNAL_FEATURES = len(TRUE_SIGNAL_COEFFS)
N_NOISE_FEATURES = 10
N_TOTAL_FEATURES = N_SIGNAL_FEATURES + N_NOISE_FEATURES


class LinearModelContract(BaseModel):
    """Pydantic v2 configuration contract enforcing valid regularization & standardization."""

    model_config = ConfigDict(frozen=True)

    alpha: float = Field(ge=0.0, description="Non-negative regularization strength.")
    l1_ratio: float = Field(default=0.5, ge=0.0, le=1.0, description="ElasticNet L1 mix in [0, 1].")
    learning_rate: float = Field(gt=0.0, le=1.0, description="Gradient descent step size.")
    epochs: int = Field(ge=10, le=10_000, description="Gradient descent iteration budget.")
    standardize_in_pipeline: bool = Field(
        default=True,
        description="Must remain True so L1/L2 penalties treat all features on comparable scales.",
    )


def ridge_objective_and_grad(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, alpha: float
) -> tuple[float, np.ndarray, float]:
    """Exact L2-regularized MSE objective and analytical gradients (bias unregularized).

    L(w, b) = (1/n) * ||X w + b - y||_2^2 + alpha * ||w||_2^2
    """
    n = float(X.shape[0])
    residual = X @ w + b - y
    mse = float(np.mean(residual**2))
    penalty = float(alpha * np.dot(w, w))
    loss = mse + penalty
    grad_w = (2.0 / n) * (X.T @ residual) + 2.0 * alpha * w
    grad_b = float((2.0 / n) * np.sum(residual))
    return loss, grad_w, grad_b


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def logistic_l2_objective_and_grad(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, l2: float
) -> tuple[float, np.ndarray, float]:
    """Exact L2-regularized Binary Cross-Entropy objective and analytical gradients.

    L(w, b) = -(1/n) * sum(y log(p) + (1 - y) log(1 - p)) + (l2 / 2) * ||w||_2^2
    """
    n = float(X.shape[0])
    logits = X @ w + b
    probs = _stable_sigmoid(logits)
    # Numerically stable softplus form: log(1 + exp(z)) - y * z
    bce = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    penalty = float(0.5 * l2 * np.dot(w, w))
    loss = bce + penalty
    diff = probs - y
    grad_w = (X.T @ diff) / n + l2 * w
    grad_b = float(np.mean(diff))
    return loss, grad_w, grad_b


def centered_finite_difference_gradcheck(
    objective_fn: Any,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    reg_strength: float,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Verify analytical gradients (grad_w, grad_b) against centered finite differences."""
    _, grad_w, grad_b = objective_fn(X, y, w, b, reg_strength)

    num_grad_w = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        loss_plus, _, _ = objective_fn(X, y, w_plus, b, reg_strength)
        loss_minus, _, _ = objective_fn(X, y, w_minus, b, reg_strength)
        num_grad_w[j] = (loss_plus - loss_minus) / (2.0 * eps)

    loss_bp, _, _ = objective_fn(X, y, w, b + eps, reg_strength)
    loss_bm, _, _ = objective_fn(X, y, w, b - eps, reg_strength)
    num_grad_b = (loss_bp - loss_bm) / (2.0 * eps)

    w_abs_err = float(np.max(np.abs(grad_w - num_grad_w)))
    w_denom = float(np.max(np.maximum(1.0, np.abs(grad_w) + np.abs(num_grad_w))))
    w_rel_err = w_abs_err / w_denom

    b_abs_err = float(abs(grad_b - num_grad_b))
    b_rel_err = b_abs_err / max(1.0, abs(grad_b) + abs(num_grad_b))

    return {
        "max_weight_rel_err": w_rel_err,
        "bias_rel_err": b_rel_err,
        "max_rel_err": max(w_rel_err, b_rel_err),
    }


@dataclass
class RidgeRegressionGD:
    """Vectorized NumPy Ridge Regression logging the full regularized objective."""

    lr: float = 0.08
    epochs: int = 300
    alpha: float = 0.05
    weights: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    bias: float = 0.0
    loss_history: list[float] = field(default_factory=list)
    data_loss_history: list[float] = field(default_factory=list)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegressionGD:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.weights = np.zeros(X_arr.shape[1], dtype=float)
        self.bias = 0.0
        self.loss_history = []
        self.data_loss_history = []

        for _ in range(self.epochs):
            reg_loss, grad_w, grad_b = ridge_objective_and_grad(
                X_arr, y_arr, self.weights, self.bias, self.alpha
            )
            mse_only = float(np.mean((X_arr @ self.weights + self.bias - y_arr) ** 2))
            self.loss_history.append(reg_loss)
            self.data_loss_history.append(mse_only)
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.weights + self.bias


@dataclass
class LogisticRegressionL2GD:
    """Vectorized NumPy L2-Regularized Logistic Regression logging the full regularized BCE."""

    lr: float = 0.25
    epochs: int = 350
    l2: float = 0.05
    weights: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    bias: float = 0.0
    loss_history: list[float] = field(default_factory=list)
    data_loss_history: list[float] = field(default_factory=list)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionL2GD:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.weights = np.zeros(X_arr.shape[1], dtype=float)
        self.bias = 0.0
        self.loss_history = []
        self.data_loss_history = []

        for _ in range(self.epochs):
            reg_loss, grad_w, grad_b = logistic_l2_objective_and_grad(
                X_arr, y_arr, self.weights, self.bias, self.l2
            )
            logits = X_arr @ self.weights + self.bias
            bce_only = float(np.mean(np.logaddexp(0.0, logits) - y_arr * logits))
            self.loss_history.append(reg_loss)
            self.data_loss_history.append(bce_only)
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _stable_sigmoid(np.asarray(X, dtype=float) @ self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def generate_sparse_regression_dataset(
    n_samples: int = 600, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Generate cloud cost regression dataset with 5 true features (including collinear pair) + 10 noise features."""
    rng = np.random.default_rng(seed)
    # Create features with intentionally different physical scales (proving StandardScaler necessity)
    f0_vcpu = rng.uniform(2.0, 64.0, size=n_samples)
    f1_ram_gb = 3.2 * f0_vcpu + rng.normal(0.0, 12.0, size=n_samples)  # Collinear with vCPU
    f2_storage_tb = rng.uniform(0.1, 20.0, size=n_samples)
    f3_egress_gb = rng.exponential(scale=450.0, size=n_samples)
    f4_cache_hit = rng.uniform(0.2, 0.98, size=n_samples)

    signal_raw = np.column_stack([f0_vcpu, f1_ram_gb, f2_storage_tb, f3_egress_gb, f4_cache_hit])
    signal_z = (signal_raw - signal_raw.mean(axis=0)) / signal_raw.std(axis=0)

    noise_scales = np.geomspace(0.05, 5000.0, N_NOISE_FEATURES)
    noise_raw = rng.normal(0.0, 1.0, size=(n_samples, N_NOISE_FEATURES)) * noise_scales

    y = 25.0 + signal_z @ TRUE_SIGNAL_COEFFS + rng.normal(0.0, 1.1, size=n_samples)

    signal_names = ["vcpu_cores", "ram_gb", "storage_tb", "egress_gb", "cache_hit_ratio"]
    noise_names = [f"noise_feat_{i:02d}" for i in range(N_NOISE_FEATURES)]
    all_names = signal_names + noise_names
    df = pd.DataFrame(np.hstack([signal_raw, noise_raw]), columns=all_names)
    return df, y, signal_names, noise_names


def generate_multiclass_workload_dataset(
    n_samples: int = 720, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Generate 4-class cloud workload classification dataset for Softmax LogisticRegression."""
    rng = np.random.default_rng(seed)
    class_names = ["batch_etl", "realtime_api", "ml_training", "archive_cold"]
    n_classes = len(class_names)
    per_class = n_samples // n_classes

    # 4 distinct feature prototypes with intentionally varied scales
    centers = np.array(
        [
            [18.0, 64.0, 1200.0, 0.25, 45.0, 0.30],   # batch_etl
            [4.0, 12.0, 150.0, 0.92, 6.0, 0.85],      # realtime_api
            [48.0, 256.0, 600.0, 0.60, 120.0, 0.72],  # ml_training
            [2.0, 8.0, 4200.0, 0.08, 2.5, 0.12],      # archive_cold
        ],
        dtype=float,
    )
    spreads = np.array([6.5, 28.0, 450.0, 0.16, 18.0, 0.18], dtype=float)

    X_blocks = []
    y_blocks = []
    for cls_idx in range(n_classes):
        block = centers[cls_idx] + rng.normal(0.0, 1.0, size=(per_class, len(spreads))) * spreads
        X_blocks.append(block)
        y_blocks.append(np.full(per_class, cls_idx, dtype=int))

    X = np.vstack(X_blocks)
    y = np.concatenate(y_blocks)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    cols = [
        "avg_vcpu",
        "memory_gb",
        "disk_io_mbps",
        "requests_per_sec_norm",
        "job_duration_min",
        "gpu_util_ratio",
    ]
    return pd.DataFrame(X, columns=cols), y, class_names


def run_gradcheck_and_gd_sanity(seed: int = 42) -> dict[str, Any]:
    """Run finite-difference gradchecks and regularized GD convergence sanity checks."""
    rng = np.random.default_rng(seed)

    # Ridge GD + gradcheck on standardized matrix
    X_reg = rng.normal(0.0, 1.0, size=(240, 6))
    true_w = np.array([2.5, -1.8, 1.2, -0.7, 0.0, 0.0])
    y_reg = 3.0 + X_reg @ true_w + rng.normal(0.0, 0.5, size=240)
    w_probe = rng.normal(0.0, 0.5, size=6)
    ridge_gc = centered_finite_difference_gradcheck(
        ridge_objective_and_grad, X_reg, y_reg, w_probe, 0.4, reg_strength=0.15
    )

    ridge_gd = RidgeRegressionGD(lr=0.1, epochs=250, alpha=0.15).fit(X_reg[:180], y_reg[:180])
    ridge_test_r2 = float(r2_score(y_reg[180:], ridge_gd.predict(X_reg[180:])))
    # Verify loss_history includes regularization penalty (strictly greater than MSE-only once weights != 0)
    ridge_penalty_gap = float(ridge_gd.loss_history[-1] - ridge_gd.data_loss_history[-1])
    ridge_monotonic = bool(
        all(
            ridge_gd.loss_history[i + 1] <= ridge_gd.loss_history[i] + 1e-10
            for i in range(len(ridge_gd.loss_history) - 1)
        )
    )

    # Logistic L2 GD + gradcheck on standardized matrix
    X_clf = rng.normal(0.0, 1.0, size=(320, 4))
    logits = 0.2 + X_clf @ np.array([2.6, -2.2, 1.7, -1.4])
    y_clf = (rng.random(320) < _stable_sigmoid(logits)).astype(float)
    w_probe_clf = rng.normal(0.0, 0.5, size=4)
    logistic_gc = centered_finite_difference_gradcheck(
        logistic_l2_objective_and_grad, X_clf, y_clf, w_probe_clf, -0.25, reg_strength=0.1
    )

    log_gd = LogisticRegressionL2GD(lr=0.3, epochs=300, l2=0.1).fit(X_clf[:220], y_clf[:220])
    log_test_acc = float(accuracy_score(y_clf[220:], log_gd.predict(X_clf[220:])))
    log_penalty_gap = float(log_gd.loss_history[-1] - log_gd.data_loss_history[-1])
    log_monotonic = bool(
        all(
            log_gd.loss_history[i + 1] <= log_gd.loss_history[i] + 1e-10
            for i in range(len(log_gd.loss_history) - 1)
        )
    )

    # Verify stronger L2 shrinks weight norm
    log_gd_weak = LogisticRegressionL2GD(lr=0.3, epochs=300, l2=0.001).fit(X_clf[:220], y_clf[:220])
    log_gd_strong = LogisticRegressionL2GD(lr=0.3, epochs=300, l2=2.0).fit(X_clf[:220], y_clf[:220])
    weak_norm = float(np.linalg.norm(log_gd_weak.weights))
    strong_norm = float(np.linalg.norm(log_gd_strong.weights))

    return {
        "ridge_gradcheck": ridge_gc,
        "logistic_gradcheck": logistic_gc,
        "ridge_start_loss": float(ridge_gd.loss_history[0]),
        "ridge_end_loss": float(ridge_gd.loss_history[-1]),
        "ridge_penalty_gap": ridge_penalty_gap,
        "ridge_monotonic": ridge_monotonic,
        "ridge_test_r2": ridge_test_r2,
        "logistic_start_loss": float(log_gd.loss_history[0]),
        "logistic_end_loss": float(log_gd.loss_history[-1]),
        "logistic_penalty_gap": log_penalty_gap,
        "logistic_monotonic": log_monotonic,
        "logistic_test_acc": log_test_acc,
        "l2_weak_norm": weak_norm,
        "l2_strong_norm": strong_norm,
    }


def benchmark_regularized_regression_and_lasso_path(seed: int = 42) -> dict[str, Any]:
    """Compare Ridge, Lasso, and ElasticNet inside StandardScaler Pipelines + full Lasso sparsity path."""
    df, y, signal_names, noise_names = generate_sparse_regression_dataset(n_samples=600, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=seed)

    models: dict[str, Pipeline] = {
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "lasso": Pipeline(
            [("scaler", StandardScaler()), ("model", Lasso(alpha=0.25, max_iter=5000, random_state=seed))]
        ),
        "elastic_net": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.12, l1_ratio=0.75, max_iter=5000, random_state=seed)),
            ]
        ),
    }

    metrics: dict[str, dict[str, Any]] = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        coef = np.asarray(pipe.named_steps["model"].coef_, dtype=float)
        signal_coefs = coef[:N_SIGNAL_FEATURES]
        noise_coefs = coef[N_SIGNAL_FEATURES:]
        metrics[name] = {
            "test_r2": float(r2_score(y_test, preds)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "total_nonzero": int(np.sum(np.abs(coef) > 1e-8)),
            "signal_nonzero": int(np.sum(np.abs(signal_coefs) > 1e-8)),
            "noise_zero_exact": int(np.sum(noise_coefs == 0.0)),
            "noise_max_abs": float(np.max(np.abs(noise_coefs))),
            "coef": coef,
        }

    # Full Lasso alpha sparsity path (always standardized via Pipeline)
    alphas = np.geomspace(1e-3, 6.0, 28)
    coef_path = np.zeros((len(alphas), N_TOTAL_FEATURES), dtype=float)
    val_rmses = np.zeros(len(alphas), dtype=float)
    noise_zeros_by_alpha = np.zeros(len(alphas), dtype=int)

    for idx, alpha in enumerate(alphas):
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("model", Lasso(alpha=float(alpha), max_iter=8000, random_state=seed))]
        )
        pipe.fit(X_train, y_train)
        coef = np.asarray(pipe.named_steps["model"].coef_, dtype=float)
        coef_path[idx] = coef
        val_rmses[idx] = float(np.sqrt(mean_squared_error(y_test, pipe.predict(X_test))))
        noise_zeros_by_alpha[idx] = int(np.sum(coef[N_SIGNAL_FEATURES:] == 0.0))

    best_idx = int(np.argmin(val_rmses))
    return {
        "models": metrics,
        "alphas": alphas,
        "coef_path": coef_path,
        "val_rmses": val_rmses,
        "noise_zeros_by_alpha": noise_zeros_by_alpha,
        "best_alpha": float(alphas[best_idx]),
        "best_alpha_rmse": float(val_rmses[best_idx]),
        "signal_names": signal_names,
        "noise_names": noise_names,
    }


def benchmark_multiclass_softmax_logistic(seed: int = 42) -> dict[str, Any]:
    """Train and evaluate multiclass Softmax LogisticRegression inside a StandardScaler Pipeline."""
    df, y, class_names = generate_multiclass_workload_dataset(n_samples=720, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, stratify=y, random_state=seed
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)
    preds = pipe.predict(X_test)

    row_sums = probs.sum(axis=1)
    max_prob_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    return {
        "n_classes": len(class_names),
        "class_names": class_names,
        "test_accuracy": float(accuracy_score(y_test, preds)),
        "test_macro_f1": float(f1_score(y_test, preds, average="macro")),
        "test_log_loss": float(log_loss(y_test, probs)),
        "max_prob_sum_err": max_prob_sum_err,
        "coef_shape": tuple(pipe.named_steps["clf"].coef_.shape),
    }


def _quantile_residual_variance_ratio(y_pred: np.ndarray, residuals: np.ndarray) -> dict[str, Any]:
    """Compare residual variance between the lowest and highest fitted-value quartiles."""
    q_edges = np.quantile(y_pred, [0.0, 0.25, 0.5, 0.75, 1.0])
    q_vars: list[float] = []
    for k in range(4):
        low, high = q_edges[k], q_edges[k + 1]
        mask = (y_pred >= low) & (y_pred <= high if k == 3 else y_pred < high)
        q_vars.append(float(np.var(residuals[mask], ddof=1)))
    ratio = q_vars[-1] / max(q_vars[0], 1e-12)
    abs_resid_corr = float(np.corrcoef(y_pred, np.abs(residuals))[0, 1])
    return {
        "quartile_variances": q_vars,
        "top_to_bottom_var_ratio": float(ratio),
        "abs_residual_fitted_corr": abs_resid_corr,
    }


def benchmark_residual_heteroscedasticity(seed: int = 42) -> dict[str, Any]:
    """Compare homoscedastic vs. heteroscedastic regression residual diagnostics across fitted quantiles."""
    rng = np.random.default_rng(seed)
    n = 500
    x = rng.uniform(1.0, 20.0, size=(n, 1))
    true_mean = 10.0 + 3.5 * x[:, 0]

    y_homo = true_mean + rng.normal(0.0, 2.2, size=n)
    # Variance grows linearly in magnitude with fitted scale (classic megaphone / funnel heteroscedasticity)
    hetero_sigma = 0.45 * (0.6 + 0.45 * x[:, 0])
    y_hetero = true_mean + rng.normal(0.0, hetero_sigma)

    pipe_homo = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=0.1))]).fit(x, y_homo)
    pred_homo = pipe_homo.predict(x)
    resid_homo = y_homo - pred_homo

    pipe_hetero = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=0.1))]).fit(x, y_hetero)
    pred_hetero = pipe_hetero.predict(x)
    resid_hetero = y_hetero - pred_hetero

    return {
        "homo_fitted": pred_homo,
        "homo_residuals": resid_homo,
        "homo_stats": _quantile_residual_variance_ratio(pred_homo, resid_homo),
        "hetero_fitted": pred_hetero,
        "hetero_residuals": resid_hetero,
        "hetero_stats": _quantile_residual_variance_ratio(pred_hetero, resid_hetero),
    }


def run_regression_classification_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run all Station 04 benchmarks and return structured diagnostics."""
    return {
        "gd_sanity": run_gradcheck_and_gd_sanity(seed=seed),
        "regularized_regression": benchmark_regularized_regression_and_lasso_path(seed=seed),
        "multiclass_softmax": benchmark_multiclass_softmax_logistic(seed=seed),
        "residual_diagnostics": benchmark_residual_heteroscedasticity(seed=seed),
    }


def build_regression_classification_figure(
    results: dict[str, Any], dpi: int = 110
) -> tuple[Any, tuple[Any, Any]]:
    """Create 2-panel diagnostic figure: Lasso Sparsity Path & Residual Heteroscedasticity."""
    import matplotlib.pyplot as plt

    reg = results["regularized_regression"]
    res = results["residual_diagnostics"]

    fig, (ax_lasso, ax_resid) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=dpi)

    # Panel 1: Lasso Regularization Sparsity Path
    log_alphas = np.log10(reg["alphas"])
    coef_path = reg["coef_path"]
    palette = ["#0F766E", "#1D4ED8", "#D97706", "#7C3AED", "#DC2626"]

    for j in range(N_NOISE_FEATURES):
        idx = N_SIGNAL_FEATURES + j
        ax_lasso.plot(
            log_alphas,
            coef_path[:, idx],
            color="#94A3B8",
            alpha=0.55,
            linewidth=1.1,
            linestyle="--",
            label="10 Noise Features (-> exact 0)" if j == 0 else None,
        )
    for j, name in enumerate(reg["signal_names"]):
        ax_lasso.plot(
            log_alphas,
            coef_path[:, j],
            color=palette[j],
            linewidth=2.2,
            label=f"Signal: {name}",
        )

    best_log_a = float(np.log10(reg["best_alpha"]))
    ax_lasso.axvline(best_log_a, color="#0F172A", linestyle=":", linewidth=1.6, label=f"Best alpha={reg['best_alpha']:.3f}")
    ax_lasso.axhline(0.0, color="#334155", linewidth=0.9)
    ax_lasso.set_title("Lasso Regularization Sparsity Path (StandardScaler Pipeline)", fontsize=11, fontweight="bold")
    ax_lasso.set_xlabel("log10(alpha)  [stronger L1 penalty ->]")
    ax_lasso.set_ylabel("Standardized Coefficient Value")
    ax_lasso.legend(loc="upper right", fontsize=8, frameon=True)
    ax_lasso.grid(alpha=0.25, linestyle="--")
    ax_lasso.spines["top"].set_visible(False)
    ax_lasso.spines["right"].set_visible(False)

    # Panel 2: Homoscedastic vs Heteroscedastic Residuals vs Fitted
    homo_ratio = res["homo_stats"]["top_to_bottom_var_ratio"]
    hetero_ratio = res["hetero_stats"]["top_to_bottom_var_ratio"]
    ax_resid.scatter(
        res["homo_fitted"],
        res["homo_residuals"],
        s=18,
        alpha=0.50,
        color="#0F766E",
        label=f"Homoscedastic (Q4/Q1 var={homo_ratio:.2f}x)",
    )
    ax_resid.scatter(
        res["hetero_fitted"],
        res["hetero_residuals"],
        s=18,
        alpha=0.55,
        color="#DC2626",
        marker="^",
        label=f"Heteroscedastic Funnel (Q4/Q1 var={hetero_ratio:.1f}x)",
    )
    ax_resid.axhline(0.0, color="#0F172A", linewidth=1.2, linestyle="--")
    ax_resid.set_title("Regression Residuals & Heteroscedasticity Diagnostics", fontsize=11, fontweight="bold")
    ax_resid.set_xlabel("Fitted Value (y_hat)")
    ax_resid.set_ylabel("Residual (y - y_hat)")
    ax_resid.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax_resid.grid(alpha=0.25, linestyle="--")
    ax_resid.spines["top"].set_visible(False)
    ax_resid.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_lasso, ax_resid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 04: Regression & Classification Diagnostics")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported PNG figure.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    contract = LinearModelContract(alpha=0.25, l1_ratio=0.7, learning_rate=0.1, epochs=250)
    results = run_regression_classification_benchmark(seed=args.seed)

    gd = results["gd_sanity"]
    reg = results["regularized_regression"]["models"]
    mc = results["multiclass_softmax"]
    res = results["residual_diagnostics"]

    print(f"Contract validated: alpha={contract.alpha}, l1_ratio={contract.l1_ratio}, standardize={contract.standardize_in_pipeline}")
    print(
        f"Gradcheck max_rel_err -> Ridge={gd['ridge_gradcheck']['max_rel_err']:.2e} | "
        f"LogisticL2={gd['logistic_gradcheck']['max_rel_err']:.2e}"
    )
    print(
        f"Regularized GD -> Ridge loss {gd['ridge_start_loss']:.2f}->{gd['ridge_end_loss']:.2f} "
        f"(penalty_gap={gd['ridge_penalty_gap']:.4f}, R2={gd['ridge_test_r2']:.4f}) | "
        f"Logistic loss {gd['logistic_start_loss']:.4f}->{gd['logistic_end_loss']:.4f} "
        f"(penalty_gap={gd['logistic_penalty_gap']:.4f}, Acc={gd['logistic_test_acc']:.4f})"
    )
    for model_name in ("ridge", "lasso", "elastic_net"):
        m = reg[model_name]
        print(
            f"Pipeline[{model_name:11s}] -> R2={m['test_r2']:.4f} | RMSE={m['test_rmse']:.4f} | "
            f"nonzero={m['total_nonzero']}/{N_TOTAL_FEATURES} | noise_exact_zero={m['noise_zero_exact']}/{N_NOISE_FEATURES}"
        )
    print(
        f"Multiclass Softmax ({mc['n_classes']} classes) -> Acc={mc['test_accuracy']:.4f} | "
        f"Macro-F1={mc['test_macro_f1']:.4f} | LogLoss={mc['test_log_loss']:.4f}"
    )
    print(
        f"Residual Q4/Q1 Variance Ratio -> Homoscedastic={res['homo_stats']['top_to_bottom_var_ratio']:.2f}x | "
        f"Heteroscedastic={res['hetero_stats']['top_to_bottom_var_ratio']:.2f}x"
    )

    if args.out is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_regression_classification_figure(results, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
