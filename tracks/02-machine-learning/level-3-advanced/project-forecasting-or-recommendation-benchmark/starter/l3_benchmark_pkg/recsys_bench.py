"""Two-stage implicit-feedback recommender benchmark (Sparse Item-CF + Implicit ALS -> LGBMRanker + Cold-Start)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import sparse
from sklearn.preprocessing import normalize

RANKER_FEATURE_COLS = [
    "cf_score",
    "als_score",
    "pop_score",
    "cf_rank_inv",
    "als_rank_inv",
    "user_activity_log",
    "cat_affinity",
    "price_gap",
    "item_quality",
    "item_recency",
]


class RecSysBenchConfig(BaseModel):
    """Strict configuration contract for the two-stage implicit recommender benchmark."""

    model_config = ConfigDict(extra="forbid")

    n_users: int = Field(default=200, ge=80, le=2000)
    n_items: int = Field(default=100, ge=40, le=1000)
    n_categories: int = Field(default=6, ge=3, le=20)
    n_cold_users: int = Field(default=10, ge=4, le=40)
    n_cold_items: int = Field(default=8, ge=4, le=30)
    top_k: int = Field(default=10, ge=5, le=25)
    stage1_candidates: int = Field(default=32, ge=20, le=80)
    als_factors: int = Field(default=8, ge=4, le=32)
    als_iters: int = Field(default=8, ge=4, le=20)
    als_reg: float = Field(default=2.5, gt=0.0, le=10.0)
    als_alpha: float = Field(default=10.0, ge=1.0, le=100.0)
    seed: int = Field(default=42, ge=0)


class RecSysModelMetrics(BaseModel):
    """Ranking accuracy, catalog coverage, and popularity-bias metrics for one recommender."""

    model_config = ConfigDict(extra="forbid")

    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage: float
    avg_rec_popularity: float
    exposure_gini: float


class ColdStartSummary(BaseModel):
    """Cold-start fallback audit across unseen users and newly launched items."""

    model_config = ConfigDict(extra="forbid")

    n_cold_users: int
    n_cold_items: int
    all_valid_length: bool
    mean_category_match_rate: float
    cold_item_exposures: int


class RecSysBenchResult(BaseModel):
    """Validated two-stage recommender benchmark output."""

    model_config = ConfigDict(extra="forbid")

    n_users: int
    n_items: int
    n_interactions: int
    matrix_sparsity: float
    top_k: int
    temporal_leakage_violations: int
    seen_mask_violations: int
    metrics: dict[str, RecSysModelMetrics]
    stage2_ndcg_lift_over_popularity: float
    stage2_ndcg_lift_over_best_stage1: float
    cold_start: ColdStartSummary


def generate_implicit_log(config: RecSysBenchConfig | None = None) -> dict[str, Any]:
    """Generate a sparse timestamped implicit-feedback log (200 users x 100 items) with cold-start holdouts."""
    cfg = config or RecSysBenchConfig()
    rng = np.random.default_rng(cfg.seed)

    n_warm_users = cfg.n_users - cfg.n_cold_users
    n_warm_items = cfg.n_items - cfg.n_cold_items
    latent_dim = 8

    item_categories = np.arange(cfg.n_items) % cfg.n_categories
    item_price_tier = rng.choice([1, 2, 3, 4], size=cfg.n_items, p=[0.25, 0.35, 0.25, 0.15])
    item_quality = np.clip(rng.normal(0.0, 1.0, size=cfg.n_items), -2.0, 2.5)
    item_age_days = rng.integers(15, 365, size=cfg.n_items)
    item_age_days[n_warm_items:] = rng.integers(1, 8, size=cfg.n_cold_items)
    item_quality[n_warm_items:] = np.clip(rng.normal(1.25, 0.30, size=cfg.n_cold_items), 0.5, 2.3)

    ranks = np.arange(1, n_warm_items + 1, dtype=float)
    rng.shuffle(ranks)
    zipf_pop = 1.0 / (ranks**0.85)
    zipf_pop_log = np.log(zipf_pop / np.mean(zipf_pop))

    cat_anchors = rng.normal(0.0, 1.15, size=(cfg.n_categories, latent_dim))
    item_latent = np.zeros((cfg.n_items, latent_dim), dtype=float)
    for i in range(cfg.n_items):
        item_latent[i] = cat_anchors[item_categories[i]] + rng.normal(0.0, 0.45, size=latent_dim)

    user_primary_cat = rng.integers(0, cfg.n_categories, size=cfg.n_users)
    user_secondary_cat = (user_primary_cat + rng.integers(1, cfg.n_categories, size=cfg.n_users)) % cfg.n_categories
    user_price_pref = rng.choice([1, 2, 3, 4], size=cfg.n_users, p=[0.25, 0.35, 0.25, 0.15])
    user_latent = np.zeros((cfg.n_users, latent_dim), dtype=float)
    for u in range(cfg.n_users):
        user_latent[u] = (
            0.75 * cat_anchors[user_primary_cat[u]]
            + 0.35 * cat_anchors[user_secondary_cat[u]]
            + rng.normal(0.0, 0.35, size=latent_dim)
        )

    items_df = pd.DataFrame(
        {
            "item_id": np.arange(cfg.n_items, dtype=int),
            "category": item_categories.astype(int),
            "price_tier": item_price_tier.astype(int),
            "quality_score": np.round(item_quality, 3),
            "age_days": item_age_days.astype(int),
            "is_cold_item": (np.arange(cfg.n_items) >= n_warm_items),
        }
    )
    users_df = pd.DataFrame(
        {
            "user_id": np.arange(cfg.n_users, dtype=int),
            "primary_cat": user_primary_cat.astype(int),
            "price_pref": user_price_pref.astype(int),
            "is_cold_user": (np.arange(cfg.n_users) >= n_warm_users),
        }
    )

    warm_item_ids = np.arange(n_warm_items, dtype=int)
    rows: list[tuple[int, int, int, float]] = []
    for u in range(n_warm_users):
        n_events = int(rng.integers(16, 30))
        latent_aff = user_latent[u] @ item_latent[:n_warm_items].T
        cat_match = (item_categories[:n_warm_items] == user_primary_cat[u]).astype(float)
        sec_match = (item_categories[:n_warm_items] == user_secondary_cat[u]).astype(float)
        price_pen = -0.85 * np.abs(item_price_tier[:n_warm_items] - user_price_pref[u])
        recency_boost = 0.70 * np.exp(-item_age_days[:n_warm_items] / 90.0)

        logits = (
            0.55 * latent_aff
            + 0.75 * zipf_pop_log
            + 0.90 * cat_match
            + 0.35 * sec_match
            + price_pen
            + 0.65 * item_quality[:n_warm_items]
            + recency_boost
        )
        logits -= np.max(logits)
        probs = np.exp(logits / 1.45)
        probs /= probs.sum()

        chosen = rng.choice(warm_item_ids, size=n_events, replace=False, p=probs)
        fit_order = np.argsort(
            1.20 * recency_boost[chosen]
            + 0.80 * price_pen[chosen]
            + 0.90 * item_quality[chosen]
            + rng.normal(0.0, 0.85, size=n_events)
        )
        ordered_items = chosen[fit_order]
        ts = np.sort(rng.integers(1_700_000_000, 1_715_000_000, size=n_events))
        for k_idx, (it, t_val) in enumerate(zip(ordered_items, ts, strict=True)):
            strength = 1.0 + max(
                0.0,
                0.55 * cat_match[it] + 0.35 * item_quality[it] - 0.25 * abs(item_price_tier[it] - user_price_pref[u]),
            )
            weight = float(np.clip(round(strength + rng.uniform(0.0, 1.5), 2), 1.0, 5.0))
            rows.append((int(u), int(it), int(t_val) + k_idx, weight))

    interactions = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "weight"])
    return {
        "interactions": interactions,
        "users_df": users_df,
        "items_df": items_df,
        "warm_users": np.arange(n_warm_users, dtype=int),
        "cold_users": np.arange(n_warm_users, cfg.n_users, dtype=int),
        "warm_items": warm_item_ids,
        "cold_items": np.arange(n_warm_items, cfg.n_items, dtype=int),
    }


def per_user_temporal_split(
    interactions: pd.DataFrame, holdout_frac: float = 0.20, min_holdout: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split each user's interaction history strictly chronologically."""
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    violations = 0

    for _, u_df in interactions.groupby("user_id", sort=True):
        u_sorted = u_df.sort_values("timestamp")
        n = len(u_sorted)
        n_test = max(min_holdout, min(5, int(round(n * holdout_frac))))
        if n <= n_test:
            train_parts.append(u_sorted)
            continue
        tr_u = u_sorted.iloc[:-n_test]
        te_u = u_sorted.iloc[-n_test:]
        if int(tr_u["timestamp"].max()) >= int(te_u["timestamp"].min()):
            violations += 1
        train_parts.append(tr_u)
        test_parts.append(te_u)

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        violations,
    )


def _build_sparse_matrix(df: pd.DataFrame, n_users: int, n_items: int) -> sparse.csr_matrix:
    return sparse.csr_matrix(
        (df["weight"].to_numpy(dtype=float), (df["user_id"].to_numpy(dtype=int), df["item_id"].to_numpy(dtype=int))),
        shape=(n_users, n_items),
        dtype=float,
    )


class PopularityRetriever:
    """Log-smoothed implicit popularity baseline."""

    def __init__(self, n_items: int) -> None:
        self.n_items = n_items
        self.item_scores = np.zeros(n_items, dtype=float)
        self.item_counts = np.zeros(n_items, dtype=float)

    def fit(self, train_df: pd.DataFrame) -> PopularityRetriever:
        counts = train_df.groupby("item_id")["weight"].agg(["count", "sum"])
        for it, row in counts.iterrows():
            idx = int(it)
            self.item_counts[idx] = float(row["count"])
            self.item_scores[idx] = float(np.log1p(row["sum"]))
        return self


class SparseItemCFRetriever:
    """Vectorized Item-Item Cosine Collaborative Filtering over scipy.sparse matrices."""

    def __init__(self, n_users: int, n_items: int, top_neighbors: int = 25) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.top_neighbors = top_neighbors
        self.R: sparse.csr_matrix | None = None
        self.S: sparse.csr_matrix | None = None

    def fit(self, train_df: pd.DataFrame) -> SparseItemCFRetriever:
        R = _build_sparse_matrix(train_df, self.n_users, self.n_items)
        R_item_norm = normalize(R, norm="l2", axis=0)
        S_dense = (R_item_norm.T @ R_item_norm).toarray()
        np.fill_diagonal(S_dense, 0.0)
        for i in range(self.n_items):
            row = S_dense[i]
            if self.top_neighbors < self.n_items:
                thresh_idx = np.argpartition(row, -self.top_neighbors)[: -self.top_neighbors]
                row[thresh_idx] = 0.0
        self.R = R
        self.S = sparse.csr_matrix(S_dense)
        return self

    def score_all(self) -> np.ndarray:
        assert self.R is not None and self.S is not None
        scores = (self.R @ self.S).toarray()
        row_norms = np.maximum(np.asarray(self.R.sum(axis=1)).ravel(), 1.0)
        return scores / row_norms[:, None]


class ImplicitALSRetriever:
    """Weighted Implicit Alternating Least Squares (Hu, Koren & Volinsky 2008)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 8,
        n_iters: int = 8,
        reg: float = 2.5,
        alpha: float = 10.0,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.n_iters = n_iters
        self.reg = reg
        self.alpha = alpha
        self.seed = seed
        self.X = np.zeros((n_users, n_factors), dtype=float)
        self.Y = np.zeros((n_items, n_factors), dtype=float)

    def fit(self, train_df: pd.DataFrame) -> ImplicitALSRetriever:
        rng = np.random.default_rng(self.seed)
        R_csr = _build_sparse_matrix(train_df, self.n_users, self.n_items)
        R_csc = R_csr.tocsc()

        self.X = rng.normal(0.0, 0.1, size=(self.n_users, self.n_factors))
        self.Y = rng.normal(0.0, 0.1, size=(self.n_items, self.n_factors))
        eye = self.reg * np.eye(self.n_factors, dtype=float)

        for _ in range(self.n_iters):
            YtY = self.Y.T @ self.Y + eye
            for u in range(self.n_users):
                start, end = R_csr.indptr[u], R_csr.indptr[u + 1]
                if start == end:
                    self.X[u] = 0.0
                    continue
                idx = R_csr.indices[start:end]
                conf_m1 = self.alpha * R_csr.data[start:end]
                Y_u = self.Y[idx]
                self.X[u] = np.linalg.solve(YtY + (Y_u.T * conf_m1) @ Y_u, Y_u.T @ (1.0 + conf_m1))

            XtX = self.X.T @ self.X + eye
            for i in range(self.n_items):
                start, end = R_csc.indptr[i], R_csc.indptr[i + 1]
                if start == end:
                    self.Y[i] = 0.0
                    continue
                idx = R_csc.indices[start:end]
                conf_m1 = self.alpha * R_csc.data[start:end]
                X_i = self.X[idx]
                self.Y[i] = np.linalg.solve(XtX + (X_i.T * conf_m1) @ X_i, X_i.T @ (1.0 + conf_m1))
        return self

    def score_all(self) -> np.ndarray:
        return self.X @ self.Y.T


def _gini_index(counts: np.ndarray) -> float:
    arr = np.sort(np.asarray(counts, dtype=float))
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    n = arr.shape[0]
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n)


def evaluate_recommendations(
    recs: dict[int, list[int]],
    test_map: dict[int, set[int]],
    item_pop_counts: np.ndarray,
    n_items: int,
    k: int = 10,
) -> RecSysModelMetrics:
    """Compute Recall@K, NDCG@K, Catalog Coverage, Average Rec Popularity, and Exposure Gini."""
    recalls: list[float] = []
    ndcgs: list[float] = []
    exposed = np.zeros(n_items, dtype=float)
    arp_vals: list[float] = []

    for u, truth in test_map.items():
        if not truth or u not in recs:
            continue
        ranked = recs[u][:k]
        hits = [1 if it in truth else 0 for it in ranked]
        recalls.append(sum(hits) / len(truth))
        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(truth), k)))
        ndcgs.append(float(dcg / idcg) if idcg > 0 else 0.0)
        for it in ranked:
            exposed[it] += 1.0
            arp_vals.append(float(item_pop_counts[it]))

    return RecSysModelMetrics(
        recall_at_k=round(float(np.mean(recalls)), 4),
        ndcg_at_k=round(float(np.mean(ndcgs)), 4),
        catalog_coverage=round(float(np.sum(exposed > 0) / n_items), 4),
        avg_rec_popularity=round(float(np.mean(arp_vals)) if arp_vals else 0.0, 2),
        exposure_gini=round(_gini_index(exposed), 4),
    )


def _build_ranking_dataset(
    history_df: pd.DataFrame,
    users_eval: list[int],
    cf_scores: np.ndarray,
    als_scores: np.ndarray,
    pop_scores: np.ndarray,
    items_df: pd.DataFrame,
    stage1_m: int,
    target_map: dict[int, set[int]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Assemble Stage-1 candidates and Stage-2 user-item ranking features using history ONLY."""
    seen_map = history_df.groupby("user_id")["item_id"].apply(set).to_dict()
    item_cat = items_df["category"].to_numpy(dtype=int)
    item_price = items_df["price_tier"].to_numpy(dtype=float)
    item_qual = items_df["quality_score"].to_numpy(dtype=float)
    item_recency = np.exp(-items_df["age_days"].to_numpy(dtype=float) / 90.0)
    n_items = len(items_df)

    user_cat_aff: dict[int, dict[int, float]] = {}
    user_mean_price: dict[int, float] = {}
    user_act: dict[int, float] = {}
    for u, u_df in history_df.groupby("user_id"):
        u_int = int(u)
        its = u_df["item_id"].to_numpy(dtype=int)
        user_act[u_int] = float(np.log1p(len(its)))
        user_mean_price[u_int] = float(np.mean(item_price[its]))
        cat_counts = Counter(item_cat[its].tolist())
        total = float(len(its))
        user_cat_aff[u_int] = {c: cnt / total for c, cnt in cat_counts.items()}

    feat_rows: list[dict[str, Any]] = []
    labels: list[int] = []
    group_sizes: list[int] = []

    for u in users_eval:
        seen = seen_map.get(u, set())
        mask = np.ones(n_items, dtype=bool)
        if seen:
            mask[list(seen)] = False

        cf_u = np.where(mask, cf_scores[u], -1e9)
        als_u = np.where(mask, als_scores[u], -1e9)
        pop_u = np.where(mask, pop_scores, -1e9)

        per_src = max(10, stage1_m // 2)
        top_cf = np.argsort(-cf_u)[:per_src].tolist()
        top_als = np.argsort(-als_u)[:per_src].tolist()
        top_pop = np.argsort(-pop_u)[: max(6, stage1_m // 5)].tolist()

        merged: list[int] = []
        seen_cands: set[int] = set()
        for src_list in (top_als, top_cf, top_pop):
            for it in src_list:
                if it not in seen and it not in seen_cands:
                    merged.append(int(it))
                    seen_cands.add(int(it))
                if len(merged) >= stage1_m:
                    break
            if len(merged) >= stage1_m:
                break

        cf_order = {it: r for r, it in enumerate(np.argsort(-cf_u).tolist(), start=1)}
        als_order = {it: r for r, it in enumerate(np.argsort(-als_u).tolist(), start=1)}
        u_cats = user_cat_aff.get(u, {})
        u_price = user_mean_price.get(u, 2.5)
        u_log_act = user_act.get(u, 0.0)
        truth = target_map.get(u, set()) if target_map is not None else set()

        group_sizes.append(len(merged))
        for it in merged:
            feat_rows.append(
                {
                    "user_id": u,
                    "item_id": it,
                    "cf_score": float(cf_scores[u, it]),
                    "als_score": float(als_scores[u, it]),
                    "pop_score": float(pop_scores[it]),
                    "cf_rank_inv": 1.0 / float(cf_order.get(it, n_items)),
                    "als_rank_inv": 1.0 / float(als_order.get(it, n_items)),
                    "user_activity_log": u_log_act,
                    "cat_affinity": float(u_cats.get(int(item_cat[it]), 0.0)),
                    "price_gap": float(abs(item_price[it] - u_price)),
                    "item_quality": float(item_qual[it]),
                    "item_recency": float(item_recency[it]),
                }
            )
            labels.append(1 if it in truth else 0)

    return pd.DataFrame(feat_rows), np.array(labels, dtype=int), group_sizes


def recommend_cold_start_fallback(
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    pop_scores: np.ndarray,
    cold_users: np.ndarray,
    cold_items: np.ndarray,
    top_k: int = 10,
) -> ColdStartSummary:
    """Category/content/recency/popularity fallback for unseen users and newly launched items."""
    item_cat = items_df["category"].to_numpy(dtype=int)
    item_price = items_df["price_tier"].to_numpy(dtype=float)
    item_qual = items_df["quality_score"].to_numpy(dtype=float)
    item_recency = np.exp(-items_df["age_days"].to_numpy(dtype=float) / 90.0)
    pop_norm = pop_scores / max(float(np.max(pop_scores)), 1.0)

    cold_user_recs: dict[int, list[int]] = {}
    cat_match_rates: list[float] = []
    cold_item_set = {int(i) for i in cold_items}
    cold_item_exposures = 0

    for u in cold_users:
        u_row = users_df.iloc[int(u)]
        p_cat = int(u_row["primary_cat"])
        p_price = float(u_row["price_pref"])

        scores = (
            1.60 * (item_cat == p_cat).astype(float)
            - 0.35 * np.abs(item_price - p_price)
            + 0.70 * item_qual
            + 0.90 * item_recency
            + 0.60 * pop_norm
        )
        ranked = np.argsort(-scores)[:top_k].astype(int).tolist()
        cold_user_recs[int(u)] = ranked
        cat_match_rates.append(float(np.mean(item_cat[ranked] == p_cat)))
        cold_item_exposures += sum(1 for it in ranked if it in cold_item_set)

    return ColdStartSummary(
        n_cold_users=int(len(cold_users)),
        n_cold_items=int(len(cold_items)),
        all_valid_length=all(len(v) == top_k and len(set(v)) == top_k for v in cold_user_recs.values()),
        mean_category_match_rate=round(float(np.mean(cat_match_rates)), 4),
        cold_item_exposures=int(cold_item_exposures),
    )


def run_recsys_benchmark(config: RecSysBenchConfig | None = None) -> RecSysBenchResult:
    """Run leak-free Stage-1 (Popularity, Sparse Item-CF, Implicit ALS) + Stage-2 LGBMRanker benchmark."""
    cfg = config or RecSysBenchConfig()
    data = generate_implicit_log(cfg)
    interactions = data["interactions"]
    users_df = data["users_df"]
    items_df = data["items_df"]

    train_df, test_df, outer_violations = per_user_temporal_split(interactions, holdout_frac=0.20, min_holdout=2)
    test_map = test_df.groupby("user_id")["item_id"].apply(set).to_dict()
    train_seen = train_df.groupby("user_id")["item_id"].apply(set).to_dict()

    # Leak-free inner chronological split for Stage-2 LGBMRanker training
    in_hist_df, in_val_df, inner_violations = per_user_temporal_split(train_df, holdout_frac=0.25, min_holdout=2)
    in_val_map = in_val_df.groupby("user_id")["item_id"].apply(set).to_dict()

    pop_in = PopularityRetriever(cfg.n_items).fit(in_hist_df)
    cf_in = SparseItemCFRetriever(cfg.n_users, cfg.n_items).fit(in_hist_df)
    als_in = ImplicitALSRetriever(
        cfg.n_users,
        cfg.n_items,
        n_factors=cfg.als_factors,
        n_iters=cfg.als_iters,
        reg=cfg.als_reg,
        alpha=cfg.als_alpha,
        seed=cfg.seed,
    ).fit(in_hist_df)

    rank_tr_df, y_rank_tr, grp_tr = _build_ranking_dataset(
        history_df=in_hist_df,
        users_eval=sorted(in_val_map.keys()),
        cf_scores=cf_in.score_all(),
        als_scores=als_in.score_all(),
        pop_scores=pop_in.item_scores,
        items_df=items_df,
        stage1_m=cfg.stage1_candidates,
        target_map=in_val_map,
    )

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=85,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        subsample_for_bin=5000,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )
    ranker.fit(rank_tr_df[RANKER_FEATURE_COLS], y_rank_tr, group=grp_tr)

    # Fit Stage-1 retrievers on full train_df and evaluate on locked temporal test_df
    pop_full = PopularityRetriever(cfg.n_items).fit(train_df)
    cf_full = SparseItemCFRetriever(cfg.n_users, cfg.n_items).fit(train_df)
    als_full = ImplicitALSRetriever(
        cfg.n_users,
        cfg.n_items,
        n_factors=cfg.als_factors,
        n_iters=cfg.als_iters,
        reg=cfg.als_reg,
        alpha=cfg.als_alpha,
        seed=cfg.seed + 7,
    ).fit(train_df)

    cf_mat = cf_full.score_all()
    als_mat = als_full.score_all()
    pop_vec = pop_full.item_scores

    eval_users = sorted(test_map.keys())
    recs_pop: dict[int, list[int]] = {}
    recs_cf: dict[int, list[int]] = {}
    recs_als: dict[int, list[int]] = {}
    seen_violations = 0

    for u in eval_users:
        seen = train_seen.get(u, set())
        mask = np.ones(cfg.n_items, dtype=bool)
        if seen:
            mask[list(seen)] = False

        p_top = np.argsort(-np.where(mask, pop_vec, -1e9))[: cfg.top_k].astype(int).tolist()
        c_top = np.argsort(-np.where(mask, cf_mat[u], -1e9))[: cfg.top_k].astype(int).tolist()
        a_top = np.argsort(-np.where(mask, als_mat[u], -1e9))[: cfg.top_k].astype(int).tolist()
        recs_pop[u], recs_cf[u], recs_als[u] = p_top, c_top, a_top
        if any(it in seen for it in p_top + c_top + a_top):
            seen_violations += 1

    rank_te_df, _, _ = _build_ranking_dataset(
        history_df=train_df,
        users_eval=eval_users,
        cf_scores=cf_mat,
        als_scores=als_mat,
        pop_scores=pop_vec,
        items_df=items_df,
        stage1_m=cfg.stage1_candidates,
        target_map=None,
    )
    rank_te_df["stage2_score"] = ranker.predict(rank_te_df[RANKER_FEATURE_COLS])

    recs_stage2: dict[int, list[int]] = {}
    for u, u_grp in rank_te_df.groupby("user_id", sort=True):
        top_items = (
            u_grp.sort_values("stage2_score", ascending=False)["item_id"]
            .head(cfg.top_k)
            .astype(int)
            .tolist()
        )
        recs_stage2[int(u)] = top_items
        if any(it in train_seen.get(int(u), set()) for it in top_items):
            seen_violations += 1

    metrics = {
        "Popularity": evaluate_recommendations(recs_pop, test_map, pop_full.item_counts, cfg.n_items, cfg.top_k),
        "ItemCF_Sparse": evaluate_recommendations(recs_cf, test_map, pop_full.item_counts, cfg.n_items, cfg.top_k),
        "Implicit_ALS": evaluate_recommendations(recs_als, test_map, pop_full.item_counts, cfg.n_items, cfg.top_k),
        "Stage2_LGBMRanker": evaluate_recommendations(recs_stage2, test_map, pop_full.item_counts, cfg.n_items, cfg.top_k),
    }

    best_stage1_ndcg = max(
        metrics["Popularity"].ndcg_at_k,
        metrics["ItemCF_Sparse"].ndcg_at_k,
        metrics["Implicit_ALS"].ndcg_at_k,
    )
    lift_pop = round(metrics["Stage2_LGBMRanker"].ndcg_at_k - metrics["Popularity"].ndcg_at_k, 4)
    lift_s1 = round(metrics["Stage2_LGBMRanker"].ndcg_at_k - best_stage1_ndcg, 4)

    cold_start = recommend_cold_start_fallback(
        users_df=users_df,
        items_df=items_df,
        pop_scores=pop_vec,
        cold_users=data["cold_users"],
        cold_items=data["cold_items"],
        top_k=cfg.top_k,
    )

    sparsity = 1.0 - (len(interactions) / float(len(data["warm_users"]) * len(data["warm_items"])))
    return RecSysBenchResult(
        n_users=cfg.n_users,
        n_items=cfg.n_items,
        n_interactions=int(len(interactions)),
        matrix_sparsity=round(float(sparsity), 4),
        top_k=cfg.top_k,
        temporal_leakage_violations=int(outer_violations + inner_violations),
        seen_mask_violations=int(seen_violations),
        metrics=metrics,
        stage2_ndcg_lift_over_popularity=lift_pop,
        stage2_ndcg_lift_over_best_stage1=lift_s1,
        cold_start=cold_start,
    )
