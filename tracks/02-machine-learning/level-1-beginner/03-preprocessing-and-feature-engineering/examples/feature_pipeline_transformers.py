#!/usr/bin/env python3
"""Station 03 Example: Train-Only Preprocessing & Feature Engineering Pipeline."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class MedianImputer:
    medians: dict[str, float] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, float | None]], cols: list[str]) -> "MedianImputer":
        for c in cols:
            vals = [float(r[c]) for r in rows if r.get(c) is not None]
            self.medians[c] = statistics.median(vals) if vals else 0.0
        return self

    def transform(self, rows: list[dict[str, float | None]], cols: list[str]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for r in rows:
            item: dict[str, float] = {}
            for c in cols:
                raw = r.get(c)
                item[f"{c}_missing"] = 1.0 if raw is None else 0.0
                item[c] = self.medians[c] if raw is None else float(raw)
            out.append(item)
        return out


@dataclass
class StandardScaler:
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, float]], cols: list[str]) -> "StandardScaler":
        if not rows:
            raise ValueError("Cannot fit StandardScaler on empty rows.")
        for c in cols:
            vals = [r[c] for r in rows]
            self.means[c] = statistics.mean(vals)
            self.stds[c] = statistics.pstdev(vals) or 1.0
        return self

    def transform(self, rows: list[dict[str, float]], cols: list[str]) -> list[dict[str, float]]:
        return [
            {**r, **{c: (r[c] - self.means[c]) / self.stds[c] for c in cols}}
            for r in rows
        ]


@dataclass
class OneHotEncoder:
    categories: dict[str, list[str]] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, str]], cols: list[str]) -> "OneHotEncoder":
        for c in cols:
            self.categories[c] = sorted({str(r.get(c, "")) for r in rows})
        return self

    def transform(self, rows: list[dict[str, str]], cols: list[str]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for r in rows:
            enc: dict[str, float] = {}
            for c in cols:
                val = str(r.get(c, ""))
                for cat in self.categories[c]:
                    enc[f"{c}__{cat}"] = 1.0 if val == cat else 0.0
            out.append(enc)
        return out


@dataclass
class SmoothedTargetEncoder:
    smoothing: float = 5.0
    global_mean: float = 0.0
    mapping: dict[str, dict[str, float]] = field(default_factory=dict)

    def fit(self, rows: list[dict[str, str]], targets: list[int], cols: list[str]) -> "SmoothedTargetEncoder":
        self.global_mean = statistics.mean(targets)
        for c in cols:
            sums: dict[str, float] = defaultdict(float)
            cnts: dict[str, int] = defaultdict(int)
            for r, y in zip(rows, targets):
                k = str(r.get(c, ""))
                sums[k] += y
                cnts[k] += 1
            self.mapping[c] = {
                k: (sums[k] + self.smoothing * self.global_mean) / (cnts[k] + self.smoothing)
                for k in cnts
            }
        return self

    def transform(self, rows: list[dict[str, str]], cols: list[str]) -> list[dict[str, float]]:
        return [
            {f"{c}_te": self.mapping[c].get(str(r.get(c, "")), self.global_mean) for c in cols}
            for r in rows
        ]


def engineer_numeric_features(imputed_row: dict[str, float], hour: int) -> dict[str, float]:
    """Create domain-specific log, ratio, and cyclical hour features."""
    angle = 2.0 * math.pi * (hour % 24) / 24.0
    spend = max(0.0, imputed_row["spend"])
    limit = max(1.0, imputed_row["credit_limit"])
    return {
        **imputed_row,
        "log_spend": math.log1p(spend),
        "utilization_ratio": spend / limit,
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
    }


def main() -> int:
    train_raw = [
        {"spend": 120.0, "credit_limit": 1000.0, "city": "Riyadh", "hour": 9},
        {"spend": None, "credit_limit": 2000.0, "city": "Jeddah", "hour": 14},
        {"spend": 850.0, "credit_limit": 1000.0, "city": "Riyadh", "hour": 22},
        {"spend": 45.0, "credit_limit": 1500.0, "city": "Dammam", "hour": 3},
    ]
    train_y = [0, 0, 1, 0]

    test_raw = [
        {"spend": 950.0, "credit_limit": 1000.0, "city": "Abha", "hour": 23},  # unseen city!
        {"spend": None, "credit_limit": None, "city": "Riyadh", "hour": 12},
    ]

    num_cols = ["spend", "credit_limit"]
    cat_cols = ["city"]

    imputer = MedianImputer().fit(train_raw, num_cols)
    tr_imp = [engineer_numeric_features(r, int(raw["hour"])) for r, raw in zip(imputer.transform(train_raw, num_cols), train_raw)]
    te_imp = [engineer_numeric_features(r, int(raw["hour"])) for r, raw in zip(imputer.transform(test_raw, num_cols), test_raw)]

    scale_cols = ["spend", "credit_limit", "log_spend", "utilization_ratio"]
    scaler = StandardScaler().fit(tr_imp, scale_cols)
    tr_scaled = scaler.transform(tr_imp, scale_cols)
    te_scaled = scaler.transform(te_imp, scale_cols)

    ohe = OneHotEncoder().fit(train_raw, cat_cols)
    te_ohe = ohe.transform(test_raw, cat_cols)

    target_enc = SmoothedTargetEncoder(smoothing=5.0).fit(train_raw, train_y, cat_cols)
    te_te = target_enc.transform(test_raw, cat_cols)

    print("Train Imputer Medians   :", imputer.medians)
    print("Unseen Test City OneHot :", te_ohe[0])
    print("Unseen Test City Target :", te_te[0])
    print("Test Row 1 Scaled Sample:", {k: round(v, 3) for k, v in te_scaled[1].items()})

    assert imputer.medians["spend"] == 120.0
    assert te_imp[1]["credit_limit_missing"] == 1.0
    assert sum(te_ohe[0].values()) == 0.0  # Unseen "Abha" safely ignored
    assert abs(te_te[0]["city_te"] - 0.25) < 1e-9  # Unseen category falls back to train prior
    assert abs(statistics.mean(r["log_spend"] for r in tr_scaled)) < 1e-9
    print("All preprocessing and feature engineering checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
