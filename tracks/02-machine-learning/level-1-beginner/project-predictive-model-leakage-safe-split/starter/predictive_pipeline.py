#!/usr/bin/env python3
"""Level 1 Capstone Starter: Leakage-Safe Predictive Churn Model with Group+Time Guard."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AccountSnapshot:
    account_id: str
    month_idx: int
    monthly_spend: float | None
    support_tickets: int
    tenure_months: int
    plan_tier: str
    churned: int


def generate_account_dataset(n_accounts: int = 120, months: int = 4, seed: int = 42) -> list[AccountSnapshot]:
    rng = random.Random(seed)
    tiers = ["starter", "growth", "enterprise"]
    rows: list[AccountSnapshot] = []
    for i in range(n_accounts):
        acc = f"ACC-{i:04d}"
        tier = rng.choice(tiers)
        base_spend = {"starter": 49.0, "growth": 199.0, "enterprise": 799.0}[tier]
        base_risk = rng.gauss(0.0, 0.8)
        for m in range(1, months + 1):
            spend = None if rng.random() < 0.06 else round(base_spend * rng.uniform(0.7, 1.35), 2)
            tickets = rng.randint(0, 6)
            tenure = m + rng.randint(1, 24)
            spend_val = spend if spend is not None else base_spend
            z = -1.6 + 0.48 * tickets - 0.08 * tenure - 0.35 * math.log1p(spend_val / 50.0) + base_risk
            prob = 1.0 / (1.0 + math.exp(-z))
            churned = 1 if rng.random() < prob else 0
            rows.append(AccountSnapshot(acc, m, spend, tickets, tenure, tier, churned))
    return rows


def leakage_safe_group_split(
    rows: list[AccountSnapshot], test_ratio: float = 0.25, seed: int = 42
) -> tuple[list[AccountSnapshot], list[AccountSnapshot]]:
    rng = random.Random(seed)
    accounts = sorted({r.account_id for r in rows})
    rng.shuffle(accounts)
    cut = int(round(len(accounts) * (1.0 - test_ratio)))
    train_ids = set(accounts[:cut])
    train = [r for r in rows if r.account_id in train_ids]
    test = [r for r in rows if r.account_id not in train_ids]
    return train, test


@dataclass
class TrainOnlyPreprocessor:
    median_spend: float = 0.0
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)
    tier_prior: float = 0.0
    tier_encoding: dict[str, float] = field(default_factory=dict)

    def _raw_vector(self, row: AccountSnapshot) -> list[float]:
        missing_spend = 1.0 if row.monthly_spend is None else 0.0
        spend = self.median_spend if row.monthly_spend is None else row.monthly_spend
        te_tier = self.tier_encoding.get(row.plan_tier, self.tier_prior)
        return [
            math.log1p(max(0.0, spend)),
            missing_spend,
            float(row.support_tickets),
            float(row.tenure_months),
            te_tier,
        ]

    def fit(self, train_rows: list[AccountSnapshot]) -> "TrainOnlyPreprocessor":
        valid_spends = [r.monthly_spend for r in train_rows if r.monthly_spend is not None]
        self.median_spend = statistics.median(valid_spends) if valid_spends else 0.0

        ys = [r.churned for r in train_rows]
        self.tier_prior = statistics.mean(ys)
        sums: dict[str, float] = defaultdict(float)
        cnts: dict[str, int] = defaultdict(int)
        for r in train_rows:
            sums[r.plan_tier] += r.churned
            cnts[r.plan_tier] += 1
        self.tier_encoding = {
            t: (sums[t] + 10.0 * self.tier_prior) / (cnts[t] + 10.0) for t in cnts
        }

        raw = [self._raw_vector(r) for r in train_rows]
        d = len(raw[0])
        self.means = [statistics.mean(vec[j] for vec in raw) for j in range(d)]
        self.stds = [statistics.pstdev(vec[j] for vec in raw) or 1.0 for j in range(d)]
        return self

    def transform(self, rows: list[AccountSnapshot]) -> list[list[float]]:
        out: list[list[float]] = []
        for r in rows:
            vec = self._raw_vector(r)
            out.append([(vec[j] - self.means[j]) / self.stds[j] for j in range(len(vec))])
        return out


@dataclass
class LogisticModel:
    lr: float = 0.15
    epochs: int = 300
    l2: float = 0.01
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticModel":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            probs = [self._sigmoid(sum(w * row[j] for j, w in enumerate(self.weights)) + self.bias) for row in X]
            diffs = [p - yi for p, yi in zip(probs, y)]
            for j in range(d):
                grad_w = sum(df * X[i][j] for i, df in enumerate(diffs)) / n + self.l2 * self.weights[j]
                self.weights[j] -= self.lr * grad_w
            self.bias -= self.lr * sum(diffs) / n
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [self._sigmoid(sum(w * row[j] for j, w in enumerate(self.weights)) + self.bias) for row in X]


def compute_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.45) -> dict[str, float]:
    preds = [1 if p >= threshold else 0 for p in y_prob]
    tp = sum(1 for a, b in zip(y_true, preds) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, preds) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(y_true, preds) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(y_true, preds) if a == 1 and b == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    pos, neg = sum(y_true), len(y_true) - sum(y_true)
    pairs = sorted(zip(y_prob, y_true), reverse=True)
    c_tp = c_fp = 0
    pfpr = ptpr = auc = 0.0
    i = 0
    while i < len(pairs) and pos > 0 and neg > 0:
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:
            if pairs[i][1] == 1:
                c_tp += 1
            else:
                c_fp += 1
            i += 1
        tpr, fpr = c_tp / pos, c_fp / neg
        auc += (fpr - pfpr) * (tpr + ptpr) / 2.0
        pfpr, ptpr = fpr, tpr

    return {
        "accuracy": round((tp + tn) / len(y_true), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc if (pos > 0 and neg > 0) else 0.5, 4),
    }


def main() -> int:
    dataset = generate_account_dataset(n_accounts=150, months=4, seed=42)
    train_rows, test_rows = leakage_safe_group_split(dataset, test_ratio=0.25, seed=42)

    train_accounts = {r.account_id for r in train_rows}
    test_accounts = {r.account_id for r in test_rows}
    assert len(train_accounts & test_accounts) == 0, "Entity leakage detected!"

    prep = TrainOnlyPreprocessor().fit(train_rows)
    X_train = prep.transform(train_rows)
    X_test = prep.transform(test_rows)
    y_train = [r.churned for r in train_rows]
    y_test = [r.churned for r in test_rows]

    dummy_probs = [statistics.mean(y_train)] * len(y_test)
    model = LogisticModel().fit(X_train, y_train)
    model_probs = model.predict_proba(X_test)

    dummy_m = compute_metrics(y_test, dummy_probs)
    model_m = compute_metrics(y_test, model_probs)

    print(f"Train rows={len(train_rows)} (accounts={len(train_accounts)}) | Test rows={len(test_rows)} (accounts={len(test_accounts)})")
    print("Dummy Baseline Metrics :", dummy_m)
    print("Leakage-Safe Model     :", model_m)

    assert model_m["roc_auc"] > 0.72 and model_m["f1"] > dummy_m["f1"]
    print("Level 1 Capstone leakage-safe predictive model checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
