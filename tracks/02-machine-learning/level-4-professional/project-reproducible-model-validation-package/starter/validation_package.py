#!/usr/bin/env python3
"""Level 4 Capstone Starter: Reproducible ML Model Validation & Release Gate Package."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def sha256_short(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def roc_auc_score(y_true: list[int], probs: list[float]) -> float:
    pos, neg = sum(y_true), len(y_true) - sum(y_true)
    if pos == 0 or neg == 0:
        return 0.5
    pairs = sorted(zip(probs, y_true), reverse=True)
    tp = fp = 0
    pfpr = ptpr = auc = 0.0
    i = 0
    while i < len(pairs):
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr, fpr = tp / pos, fp / neg
        auc += (fpr - pfpr) * (tpr + ptpr) / 2.0
        pfpr, ptpr = fpr, tpr
    return round(auc, 4)


def psi_drift(expected: list[float], actual: list[float], bins: int = 6) -> float:
    lo, hi = min(expected), max(expected)
    step = (hi - lo) / bins if hi > lo else 1.0

    def _props(vals: list[float]) -> list[float]:
        cnt = [0] * bins
        for v in vals:
            cnt[max(0, min(bins - 1, int((v - lo) / step)))] += 1
        return [max(1e-4, c / len(vals)) for c in cnt]

    return round(sum((a - e) * math.log(a / e) for e, a in zip(_props(expected), _props(actual))), 4)


@dataclass(frozen=True)
class ValidationReport:
    model_name: str
    dataset_sha256: str
    reproducible: bool
    zero_leakage: bool
    roc_auc: float
    brier_score: float
    tpr_fairness_gap: float
    noise_flip_rate: float
    max_psi_drift: float
    p95_latency_ms: float
    decision: str
    failures: tuple[str, ...]


class ReproducibleValidatorPackage:
    """Runs deterministic reproducibility, leakage, quality, fairness, robustness, and drift gates."""

    def __init__(self, min_auc: float = 0.78, max_brier: float = 0.19, max_tpr_gap: float = 0.06, max_psi: float = 0.25):
        self.min_auc = min_auc
        self.max_brier = max_brier
        self.max_tpr_gap = max_tpr_gap
        self.max_psi = max_psi

    @staticmethod
    def _train_model(X_tr: list[list[float]], y_tr: list[int], seed: int) -> tuple[list[float], float, list[float], list[float]]:
        rng = random.Random(seed)
        idxs = list(range(len(X_tr)))
        rng.shuffle(idxs)
        d = len(X_tr[0])
        means = [statistics.mean(X_tr[i][j] for i in idxs) for j in range(d)]
        stds = [statistics.pstdev(X_tr[i][j] for i in idxs) or 1.0 for j in range(d)]
        Xs = [[(X_tr[i][j] - means[j]) / stds[j] for j in range(d)] for i in idxs]
        ys = [y_tr[i] for i in idxs]
        w, b = [0.0] * d, 0.0
        for _ in range(220):
            diffs = [sigmoid(sum(wi * xj for wi, xj in zip(w, r)) + b) - yi for r, yi in zip(Xs, ys)]
            for j in range(d):
                w[j] -= 0.22 * (sum(df * Xs[i][j] for i, df in enumerate(diffs)) / len(Xs) + 0.01 * w[j])
            b -= 0.22 * sum(diffs) / len(Xs)
        return w, b, means, stds

    @staticmethod
    def _predict(X: list[list[float]], w: list[float], b: float, means: list[float], stds: list[float]) -> list[float]:
        return [
            round(sigmoid(sum(w[j] * ((r[j] - means[j]) / stds[j]) for j in range(len(w))) + b), 8)
            for r in X
        ]

    def validate(
        self,
        model_name: str,
        train_entities: set[str],
        test_entities: set[str],
        X_tr: list[list[float]],
        y_tr: list[int],
        X_te: list[list[float]],
        y_te: list[int],
        te_groups: list[str],
        seed: int = 42,
    ) -> ValidationReport:
        ds_hash = sha256_short(
            {
                "X_tr": X_tr,
                "y_tr": y_tr,
                "X_te": X_te,
                "y_te": y_te,
                "te_groups": te_groups,
            }
        )

        # Gate 1: Reproducibility replay
        w1, b1, m1, s1 = self._train_model(X_tr, y_tr, seed=seed)
        w2, b2, m2, s2 = self._train_model(X_tr, y_tr, seed=seed)
        p1 = self._predict(X_te, w1, b1, m1, s1)
        p2 = self._predict(X_te, w2, b2, m2, s2)
        reproducible = (p1 == p2) and (w1 == w2)

        # Gate 2: Zero entity leakage
        zero_leakage = len(train_entities & test_entities) == 0

        # Gate 3: Quality + Calibration + Latency
        lat_list: list[float] = []
        for row in X_te:
            t0 = time.perf_counter()
            self._predict([row], w1, b1, m1, s1)
            lat_list.append((time.perf_counter() - t0) * 1000)
        lat_list.sort()
        p95_ms = round(lat_list[int(0.95 * (len(lat_list) - 1))], 4)
        auc = roc_auc_score(y_te, p1)
        brier = round(sum((p - y) ** 2 for p, y in zip(p1, y_te)) / len(y_te), 5)

        # Gate 4: Fairness TPR gap & Perturbation Robustness
        tprs: list[float] = []
        for g in sorted(set(te_groups)):
            pos_idx = [i for i in range(len(y_te)) if te_groups[i] == g and y_te[i] == 1]
            tprs.append(sum(1 for i in pos_idx if p1[i] >= 0.5) / len(pos_idx) if pos_idx else 0.0)
        tpr_gap = round(max(tprs) - min(tprs), 4)

        rng = random.Random(seed)
        X_noisy = [[v + rng.gauss(0, 0.08) for v in row] for row in X_te]
        p_noisy = self._predict(X_noisy, w1, b1, m1, s1)
        flip_rate = round(sum(1 for a, b_p in zip(p1, p_noisy) if (a >= 0.5) != (b_p >= 0.5)) / len(p1), 4)

        # Gate 5: Feature PSI Drift (train vs test)
        max_psi = max(psi_drift([r[j] for r in X_tr], [r[j] for r in X_te]) for j in range(len(X_tr[0])))

        failures: list[str] = []
        if not reproducible:
            failures.append("Reproducibility replay failed.")
        if not zero_leakage:
            failures.append("Entity leakage detected across train/test splits.")
        if auc < self.min_auc:
            failures.append(f"ROC-AUC {auc:.3f} below {self.min_auc:.3f}.")
        if brier > self.max_brier:
            failures.append(f"Brier {brier:.3f} above {self.max_brier:.3f}.")
        if tpr_gap > self.max_tpr_gap:
            failures.append(f"TPR fairness gap {tpr_gap:.3f} exceeds {self.max_tpr_gap:.3f}.")
        if max_psi >= self.max_psi:
            failures.append(f"PSI drift {max_psi:.3f} >= {self.max_psi:.3f}.")

        return ValidationReport(
            model_name=model_name,
            dataset_sha256=ds_hash,
            reproducible=reproducible,
            zero_leakage=zero_leakage,
            roc_auc=auc,
            brier_score=brier,
            tpr_fairness_gap=tpr_gap,
            noise_flip_rate=flip_rate,
            max_psi_drift=max_psi,
            p95_latency_ms=p95_ms,
            decision="APPROVED" if not failures else "BLOCKED",
            failures=tuple(failures),
        )


def main() -> int:
    rng = random.Random(42)
    X, y, groups, entities = [], [], [], []
    for i in range(420):
        g = "Group_A" if i % 2 == 0 else "Group_B"
        x0, x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        z = 1.6 * x0 - 1.2 * x1 + 0.5 * x2
        X.append([x0, x1, x2])
        y.append(1 if rng.random() < sigmoid(z) else 0)
        groups.append(g)
        entities.append(f"ENT-{i:04d}")

    pkg = ReproducibleValidatorPackage()
    clean_rep = pkg.validate(
        "RiskModel-v2.0",
        set(entities[:300]), set(entities[300:]),
        X[:300], y[:300], X[300:], y[300:], groups[300:], seed=42,
    )
    leaky_rep = pkg.validate(
        "RiskModel-Leaky",
        set(entities[:300]), set(entities[290:]),  # Intentional entity overlap!
        X[:300], y[:300], X[290:], y[290:], groups[290:], seed=42,
    )

    print("Clean Validation Report :", json.dumps(asdict(clean_rep), indent=2))
    print("Leaky Validation Decision:", leaky_rep.decision, leaky_rep.failures)

    # Verify dataset fingerprint covers rows beyond the first 5 samples
    X_mut = [list(row) for row in X]
    X_mut[200][0] += 0.5
    mut_rep = pkg.validate(
        "RiskModel-Mutated",
        set(entities[:300]), set(entities[300:]),
        X_mut[:300], y[:300], X_mut[300:], y[300:], groups[300:], seed=42,
    )

    assert clean_rep.decision == "APPROVED" and clean_rep.reproducible and clean_rep.zero_leakage
    assert leaky_rep.decision == "BLOCKED" and not leaky_rep.zero_leakage
    assert mut_rep.dataset_sha256 != clean_rep.dataset_sha256
    print("Level 4 Capstone reproducible validation package checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
