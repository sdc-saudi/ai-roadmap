#!/usr/bin/env python3
"""Station 07: Nested CV, Grid/Random/Halving Search, Optuna TPE+Pruning & Multi-Objective Pareto."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    GridSearchCV,
    HalvingRandomSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", message="IProgress not found")
import optuna  # noqa: E402

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


class HPOBudgetConfig(BaseModel):
    """Validated compute and cross-validation budget for leak-free HPO."""

    outer_folds: int = Field(default=4, ge=3, le=10)
    inner_folds: int = Field(default=3, ge=2, le=5)
    n_optuna_trials: int = Field(default=16, ge=6, le=80)
    n_pareto_trials: int = Field(default=18, ge=8, le=80)
    seed: int = Field(default=42, ge=0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def make_hpo_tabular_dataset(n_samples: int = 640, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate nonlinear imbalanced tabular risk dataset (~25% positive) with 5% missingness."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, n_samples)
    x1 = rng.normal(0.0, 1.0, n_samples)
    x2 = rng.normal(0.0, 1.0, n_samples)
    x3 = rng.normal(0.0, 1.0, n_samples)
    x4 = rng.normal(0.0, 1.0, n_samples)
    noise_1 = rng.normal(0.0, 1.0, n_samples)
    noise_2 = rng.normal(0.0, 1.0, n_samples)

    logits = (
        1.75 * (x0 * x1)
        + 1.35 * x2
        - 1.15 * x3
        + 1.05 * ((x4 > 0.4) & (x0 > -0.3)).astype(float)
        - 1.30
        + rng.normal(0.0, 0.45, n_samples)
    )
    y = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logits)).astype(np.int64)

    df = pd.DataFrame(
        {
            "risk_interaction_a": x0,
            "risk_interaction_b": x1,
            "velocity_score": x2,
            "tenure_score": x3,
            "burst_index": x4,
            "noise_a": noise_1,
            "noise_b": noise_2,
        }
    )
    # Inject 5% missing values so SimpleImputer inside Pipeline is genuinely exercised without leakage
    miss_mask = rng.uniform(0.0, 1.0, df.shape) < 0.05
    df = df.mask(miss_mask)
    return df, y


def build_lgbm_pipeline(seed: int = 42, **lgbm_kwargs: Any) -> Pipeline:
    """Build a strictly leak-free Imputer + LightGBM Pipeline (n_jobs=1, verbose=-1)."""
    params = {
        "n_estimators": 80,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 15,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": 1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lgb.LGBMClassifier(**params)),
        ]
    )


def compare_hpo_search_strategies(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_trials: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare GridSearchCV, RandomizedSearchCV, HalvingRandomSearchCV, and Optuna TPE + MedianPruner."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    base_pipe = build_lgbm_pipeline(seed=seed)

    # 1) GridSearchCV (12 configurations)
    grid_space = {
        "model__learning_rate": [0.04, 0.10],
        "model__num_leaves": [7, 15, 31],
        "model__min_child_samples": [10, 25],
    }
    t0 = time.perf_counter()
    grid_search = GridSearchCV(
        base_pipe, param_grid=grid_space, scoring="average_precision", cv=cv, n_jobs=1, refit=True
    ).fit(X_dev, y_dev)
    grid_ms = (time.perf_counter() - t0) * 1000.0
    grid_test_ap = float(average_precision_score(y_test, grid_search.predict_proba(X_test)[:, 1]))

    # 2) RandomizedSearchCV (12 draws over richer space)
    rand_space = {
        "model__learning_rate": [0.03, 0.05, 0.08, 0.12, 0.18],
        "model__num_leaves": [7, 11, 15, 23, 31],
        "model__min_child_samples": [8, 12, 18, 25, 35],
        "model__reg_lambda": [0.1, 0.5, 1.0, 3.0, 8.0],
        "model__n_estimators": [50, 80, 110, 140],
    }
    t1 = time.perf_counter()
    rand_search = RandomizedSearchCV(
        base_pipe,
        param_distributions=rand_space,
        n_iter=12,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=seed,
        refit=True,
    ).fit(X_dev, y_dev)
    rand_ms = (time.perf_counter() - t1) * 1000.0
    rand_test_ap = float(average_precision_score(y_test, rand_search.predict_proba(X_test)[:, 1]))

    # 3) HalvingRandomSearchCV (successive halving on n_estimators resource)
    halving_space = {
        "model__learning_rate": [0.03, 0.06, 0.10, 0.16],
        "model__num_leaves": [7, 15, 23, 31],
        "model__min_child_samples": [10, 18, 28],
        "model__reg_lambda": [0.2, 1.0, 5.0],
    }
    t2 = time.perf_counter()
    halving_search = HalvingRandomSearchCV(
        base_pipe,
        param_distributions=halving_space,
        resource="model__n_estimators",
        min_resources=30,
        max_resources=120,
        factor=2,
        n_candidates=12,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=seed,
        refit=True,
    ).fit(X_dev, y_dev)
    halving_ms = (time.perf_counter() - t2) * 1000.0
    halving_test_ap = float(average_precision_score(y_test, halving_search.predict_proba(X_test)[:, 1]))

    # 4) Optuna Bayesian TPESampler + MedianPruner with fold-level intermediate pruning
    folds = list(cv.split(X_dev, y_dev))
    t3 = time.perf_counter()
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 45, 140),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.22, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 6, 32),
            "min_child_samples": trial.suggest_int("min_child_samples", 8, 35),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.05, 10.0, log=True),
        }
        fold_scores: list[float] = []
        for step, (tr_idx, va_idx) in enumerate(folds):
            pipe = build_lgbm_pipeline(seed=seed, **params)
            pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            probs = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
            fold_scores.append(float(average_precision_score(y_dev[va_idx], probs)))
            running_mean = float(np.mean(fold_scores))
            trial.report(running_mean, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    optuna_ms = (time.perf_counter() - t3) * 1000.0
    best_opt_pipe = build_lgbm_pipeline(seed=seed, **study.best_params).fit(X_dev, y_dev)
    optuna_test_ap = float(average_precision_score(y_test, best_opt_pipe.predict_proba(X_test)[:, 1]))

    trial_history = [
        {
            "number": int(t.number),
            "state": t.state.name,
            "value": float(t.value) if t.value is not None else None,
        }
        for t in study.trials
    ]

    return {
        "grid_search": {
            "cv_pr_auc": float(grid_search.best_score_),
            "test_pr_auc": grid_test_ap,
            "elapsed_ms": float(grid_ms),
            "n_candidates": int(len(grid_search.cv_results_["mean_test_score"])),
            "best_params": dict(grid_search.best_params_),
        },
        "random_search": {
            "cv_pr_auc": float(rand_search.best_score_),
            "test_pr_auc": rand_test_ap,
            "elapsed_ms": float(rand_ms),
            "n_candidates": 12,
            "best_params": dict(rand_search.best_params_),
        },
        "halving_random_search": {
            "cv_pr_auc": float(halving_search.best_score_),
            "test_pr_auc": halving_test_ap,
            "elapsed_ms": float(halving_ms),
            "n_iterations": int(halving_search.n_iterations_),
            "best_params": dict(halving_search.best_params_),
        },
        "optuna_tpe": {
            "cv_pr_auc": float(study.best_value),
            "test_pr_auc": optuna_test_ap,
            "elapsed_ms": float(optuna_ms),
            "n_trials": int(len(study.trials)),
            "n_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
            "best_params": dict(study.best_params),
            "trial_history": trial_history,
        },
    }


def run_nested_cv_with_optimism_audit(
    X: pd.DataFrame,
    y: np.ndarray,
    config: HPOBudgetConfig | None = None,
) -> dict[str, Any]:
    """Run true Nested CV (outer unbiased test folds x inner Optuna TPE) and quantify winner's curse optimism."""
    cfg = config or HPOBudgetConfig()
    outer_cv = StratifiedKFold(n_splits=cfg.outer_folds, shuffle=True, random_state=cfg.seed)

    outer_fold_records: list[dict[str, Any]] = []
    for fold_idx, (dev_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        X_dev, y_dev = X.iloc[dev_idx], y[dev_idx]
        X_te, y_te = X.iloc[test_idx], y[test_idx]
        inner_cv = StratifiedKFold(n_splits=cfg.inner_folds, shuffle=True, random_state=cfg.seed + fold_idx + 1)
        inner_folds = list(inner_cv.split(X_dev, y_dev))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg.seed + fold_idx + 1),
        )

        def _inner_obj(
            trial: optuna.Trial,
            _inner_folds: list[tuple[np.ndarray, np.ndarray]] = inner_folds,
            _fold_idx: int = fold_idx,
            _x_dev: pd.DataFrame = X_dev,
            _y_dev: np.ndarray = y_dev,
        ) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 40, 130),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.25, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 6, 31),
                "min_child_samples": trial.suggest_int("min_child_samples", 6, 30),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.05, 8.0, log=True),
            }
            scores: list[float] = []
            for tr_i, va_i in _inner_folds:
                pipe = build_lgbm_pipeline(seed=cfg.seed + _fold_idx, **params)
                pipe.fit(_x_dev.iloc[tr_i], _y_dev[tr_i])
                p = pipe.predict_proba(_x_dev.iloc[va_i])[:, 1]
                scores.append(float(average_precision_score(_y_dev[va_i], p)))
            return float(np.mean(scores))

        study.optimize(_inner_obj, n_trials=10, show_progress_bar=False)
        best_pipe = build_lgbm_pipeline(seed=cfg.seed + fold_idx, **study.best_params).fit(X_dev, y_dev)
        outer_score = float(average_precision_score(y_te, best_pipe.predict_proba(X_te)[:, 1]))

        outer_fold_records.append(
            {
                "outer_fold": fold_idx + 1,
                "inner_best_pr_auc": float(study.best_value),
                "outer_unbiased_pr_auc": outer_score,
                "optimism_gap": float(study.best_value - outer_score),
            }
        )

    inner_mean = float(np.mean([r["inner_best_pr_auc"] for r in outer_fold_records]))
    outer_mean = float(np.mean([r["outer_unbiased_pr_auc"] for r in outer_fold_records]))
    outer_std = float(np.std([r["outer_unbiased_pr_auc"] for r in outer_fold_records]))
    optimism_delta = float(inner_mean - outer_mean)

    # Controlled pure winner's-curse audit: selecting max over 24 configs on an inner validation split
    # and evaluating the exact selected model (same training rows) on the untouched outer fold.
    rng = np.random.default_rng(cfg.seed + 7)
    X_small = pd.DataFrame(rng.normal(0.0, 1.0, (200, 14)), columns=[f"f{i}" for i in range(14)])
    logits_s = (
        0.70 * X_small["f0"]
        - 0.65 * X_small["f1"]
        + 0.55 * (X_small["f0"] * X_small["f2"])
        + rng.normal(0.0, 1.25, 200)
    )
    y_small = (rng.uniform(0.0, 1.0, 200) < _sigmoid(logits_s)).astype(np.int64)
    small_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    small_inner_bests: list[float] = []
    small_outer_evals: list[float] = []
    candidate_configs = [
        {"n_estimators": n_est, "learning_rate": lr, "num_leaves": nl, "min_child_samples": mcs}
        for n_est in (25, 70)
        for lr in (0.04, 0.14, 0.28)
        for nl in (4, 15)
        for mcs in (5, 16)
    ]
    for fi, (di, ti) in enumerate(small_outer.split(X_small, y_small)):
        X_tr_s, X_va_s, y_tr_s, y_va_s = train_test_split(
            X_small.iloc[di], y_small[di], test_size=0.25, stratify=y_small[di], random_state=cfg.seed + fi
        )
        best_val_ap = -1.0
        best_pipe_s: Pipeline | None = None
        for cand in candidate_configs:
            pipe_s = build_lgbm_pipeline(seed=cfg.seed + fi, **cand).fit(X_tr_s, y_tr_s)
            va_ap = float(average_precision_score(y_va_s, pipe_s.predict_proba(X_va_s)[:, 1]))
            if va_ap > best_val_ap:
                best_val_ap = va_ap
                best_pipe_s = pipe_s
        assert best_pipe_s is not None
        small_inner_bests.append(best_val_ap)
        small_outer_evals.append(
            float(average_precision_score(y_small[ti], best_pipe_s.predict_proba(X_small.iloc[ti])[:, 1]))
        )
    wc_inner_mean = float(np.mean(small_inner_bests))
    wc_outer_mean = float(np.mean(small_outer_evals))

    return {
        "outer_folds": outer_fold_records,
        "inner_mean_pr_auc": inner_mean,
        "outer_mean_pr_auc": outer_mean,
        "outer_std_pr_auc": outer_std,
        "optimism_delta": optimism_delta,
        "winners_curse_audit": {
            "inner_mean_pr_auc": wc_inner_mean,
            "outer_mean_pr_auc": wc_outer_mean,
            "optimism_delta": float(wc_inner_mean - wc_outer_mean),
        },
    }


def is_pareto_dominated(candidate: tuple[float, float], others: list[tuple[float, float]]) -> bool:
    """Return True iff another point has >= PR-AUC and <= cost with at least one strict inequality."""
    cand_ap, cand_cost = candidate
    for other_ap, other_cost in others:
        if (other_ap >= cand_ap and other_cost <= cand_cost) and (other_ap > cand_ap or other_cost < cand_cost):
            return True
    return False


def run_multi_objective_pareto_hpo(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    n_trials: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Optuna multi-objective Pareto HPO: maximize CV PR-AUC vs minimize p95 batch inference latency & complexity."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(cv.split(X_dev, y_dev))
    probe_batch = X_dev.iloc[:128]

    sampler = optuna.samplers.NSGAIISampler(seed=seed)
    study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)

    def _pareto_objective(trial: optuna.Trial) -> tuple[float, float]:
        n_est = trial.suggest_int("n_estimators", 20, 180)
        num_leaves = trial.suggest_int("num_leaves", 4, 36)
        lr = trial.suggest_float("learning_rate", 0.03, 0.22, log=True)
        reg_lambda = trial.suggest_float("reg_lambda", 0.1, 8.0, log=True)

        fold_aps: list[float] = []
        latencies_ms: list[float] = []
        for tr_idx, va_idx in folds:
            pipe = build_lgbm_pipeline(
                seed=seed,
                n_estimators=n_est,
                num_leaves=num_leaves,
                learning_rate=lr,
                reg_lambda=reg_lambda,
            )
            pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            probs = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
            fold_aps.append(float(average_precision_score(y_dev[va_idx], probs)))

            # Measure real p95 inference latency over repeated batch calls
            for _ in range(5):
                ts = time.perf_counter()
                pipe.predict_proba(probe_batch)
                latencies_ms.append((time.perf_counter() - ts) * 1000.0)

        cv_ap = float(np.mean(fold_aps))
        p95_ms = float(np.percentile(latencies_ms, 95))
        leaf_complexity = float(n_est * num_leaves)
        trial.set_user_attr("p95_latency_ms", p95_ms)
        trial.set_user_attr("leaf_complexity", leaf_complexity)
        # Optimize (maximize PR-AUC, minimize deterministic leaf_complexity proxy strongly correlated with p95 latency)
        return cv_ap, leaf_complexity

    study.optimize(_pareto_objective, n_trials=n_trials, show_progress_bar=False)

    all_trials: list[dict[str, Any]] = []
    pareto_nums = {t.number for t in study.best_trials}
    for t in study.trials:
        if t.values is None:
            continue
        all_trials.append(
            {
                "number": int(t.number),
                "cv_pr_auc": float(t.values[0]),
                "leaf_complexity": float(t.values[1]),
                "p95_latency_ms": float(t.user_attrs["p95_latency_ms"]),
                "is_pareto": t.number in pareto_nums,
                "params": dict(t.params),
            }
        )

    pareto_front = sorted([t for t in all_trials if t["is_pareto"]], key=lambda item: item["leaf_complexity"])
    return {
        "n_trials": len(all_trials),
        "all_trials": all_trials,
        "pareto_front": pareto_front,
    }


def run_hpo_nested_cv_benchmark(config: HPOBudgetConfig | None = None) -> dict[str, Any]:
    """Execute complete Station 07 benchmark: 4-way HPO, Nested CV optimism audit, and Pareto front."""
    cfg = config or HPOBudgetConfig()
    X_df, y = make_hpo_tabular_dataset(n_samples=640, seed=cfg.seed)
    X_dev, X_te, y_dev, y_te = train_test_split(X_df, y, test_size=0.25, stratify=y, random_state=cfg.seed)

    search_comp = compare_hpo_search_strategies(
        X_dev, y_dev, X_te, y_te, n_trials=cfg.n_optuna_trials, seed=cfg.seed
    )
    nested_res = run_nested_cv_with_optimism_audit(X_df, y, config=cfg)
    pareto_res = run_multi_objective_pareto_hpo(X_dev, y_dev, n_trials=cfg.n_pareto_trials, seed=cfg.seed)

    return {
        "config": cfg.model_dump(),
        "n_samples": len(X_df),
        "search_comparison": search_comp,
        "nested_cv": nested_res,
        "pareto": pareto_res,
    }


def build_hpo_nested_cv_figure(
    results: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """Build 3-panel diagnostic figure: Optuna history, Nested CV optimism gap, and Pareto frontier."""
    fig, (ax_hist, ax_nest, ax_pareto) = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)

    # Panel 1: Optuna TPE Optimization History
    hist = results["search_comparison"]["optuna_tpe"]["trial_history"]
    comp_x = [t["number"] for t in hist if t["value"] is not None]
    comp_y = [t["value"] for t in hist if t["value"] is not None]
    best_so_far = np.maximum.accumulate(comp_y)
    pruned_x = [t["number"] for t in hist if t["state"] == "PRUNED"]

    ax_hist.scatter(comp_x, comp_y, color="#2563EB", s=34, alpha=0.85, label="Completed Trial")
    ax_hist.plot(comp_x, best_so_far, color="#0B6E4F", lw=2.3, label="Best-So-Far PR-AUC")
    if pruned_x:
        y_floor = min(comp_y) - 0.015
        ax_hist.scatter(pruned_x, [y_floor] * len(pruned_x), color="#DC2626", marker="x", s=42, label="MedianPruner Cut")
    ax_hist.set_title("Optuna TPE History & Pruning", fontsize=10.5, fontweight="bold")
    ax_hist.set_xlabel("Trial #")
    ax_hist.set_ylabel("Inner CV PR-AUC")
    ax_hist.grid(True, alpha=0.25)
    ax_hist.legend(frameon=False, fontsize=8.0, loc="lower right")

    # Panel 2: Nested CV Inner Optimism vs Outer Unbiased Generalization
    ncv = results["nested_cv"]
    folds = [r["outer_fold"] for r in ncv["outer_folds"]]
    x_pos = np.arange(len(folds) + 1)
    inner_vals = [r["inner_best_pr_auc"] for r in ncv["outer_folds"]] + [ncv["winners_curse_audit"]["inner_mean_pr_auc"]]
    outer_vals = [r["outer_unbiased_pr_auc"] for r in ncv["outer_folds"]] + [ncv["winners_curse_audit"]["outer_mean_pr_auc"]]
    w = 0.36
    ax_nest.bar(x_pos - w / 2, inner_vals, width=w, color="#F59E0B", label="Inner Best (Optimistic)")
    ax_nest.bar(x_pos + w / 2, outer_vals, width=w, color="#0B6E4F", label="Outer Fold (Unbiased)")
    ax_nest.set_xticks(x_pos)
    ax_nest.set_xticklabels([f"F{f}" for f in folds] + ["WC Audit"])
    wc_gap = ncv["winners_curse_audit"]["optimism_delta"]
    ax_nest.set_title(f"Nested CV Optimism (WC Δ = +{wc_gap:.3f})", fontsize=10.5, fontweight="bold")
    ax_nest.set_ylabel("PR-AUC")
    ax_nest.set_ylim(0.0, 1.02)
    ax_nest.grid(True, axis="y", alpha=0.25)
    ax_nest.legend(frameon=False, fontsize=8.0, loc="lower right")

    # Panel 3: Multi-Objective Pareto Frontier (PR-AUC vs Leaf Complexity / Latency)
    all_t = results["pareto"]["all_trials"]
    dom = [t for t in all_t if not t["is_pareto"]]
    front = results["pareto"]["pareto_front"]
    ax_pareto.scatter(
        [t["leaf_complexity"] for t in dom],
        [t["cv_pr_auc"] for t in dom],
        color="#94A3B8",
        s=32,
        alpha=0.75,
        label="Dominated Trials",
    )
    ax_pareto.plot(
        [t["leaf_complexity"] for t in front],
        [t["cv_pr_auc"] for t in front],
        color="#0B6E4F",
        lw=2.2,
        marker="o",
        ms=6,
        label=f"Pareto Front ({len(front)} optimal)",
    )
    ax_pareto.set_title("Multi-Objective Pareto Front (PR-AUC vs Cost)", fontsize=10.5, fontweight="bold")
    ax_pareto.set_xlabel("Model Leaf Complexity (n_estimators x num_leaves)")
    ax_pareto.set_ylabel("CV PR-AUC (Maximize)")
    ax_pareto.grid(True, alpha=0.25)
    ax_pareto.legend(frameon=False, fontsize=8.0, loc="lower right")

    for ax in (ax_hist, ax_nest, ax_pareto):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_hist, ax_nest, ax_pareto)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 07: Nested CV, Optuna TPE & Multi-Objective Pareto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args(argv)

    cfg = HPOBudgetConfig(seed=args.seed)
    res = run_hpo_nested_cv_benchmark(config=cfg)
    print(f"Dataset: {res['n_samples']} rows | Search Strategy Comparison (CV vs Locked Test PR-AUC):")
    for name, info in res["search_comparison"].items():
        print(
            f"  {name:22s} -> CV PR-AUC={info['cv_pr_auc']:.4f} | Test PR-AUC={info['test_pr_auc']:.4f} "
            f"| Time={info['elapsed_ms']:.0f}ms"
        )
    ncv = res["nested_cv"]
    wc = ncv["winners_curse_audit"]
    print(
        f"Nested CV ({cfg.outer_folds}x{cfg.inner_folds}): Inner={ncv['inner_mean_pr_auc']:.4f} | "
        f"Outer={ncv['outer_mean_pr_auc']:.4f} ± {ncv['outer_std_pr_auc']:.4f} | "
        f"Controlled Winner's Curse Δ={wc['optimism_delta']:+.4f}"
    )
    pf = res["pareto"]["pareto_front"]
    print(f"Multi-Objective Pareto Front: {len(pf)} non-dominated configs out of {res['pareto']['n_trials']} trials")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_hpo_nested_cv_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
