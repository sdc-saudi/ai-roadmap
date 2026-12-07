#!/usr/bin/env python3
"""Station 02 Example: Leakage-Safe Splitting (Stratified, Group, Temporal) vs Leaky Pipeline."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class SampleRecord:
    row_id: int
    entity_id: str
    day: int
    x: float
    label: int


def generate_grouped_records(n_entities: int = 80, obs_per_entity: int = 5, seed: int = 42) -> list[SampleRecord]:
    """Generate repeated observations per user where entity baseline strongly correlates with label."""
    rng = random.Random(seed)
    records: list[SampleRecord] = []
    rid = 0
    for eid in range(n_entities):
        user_latent = rng.gauss(0.0, 1.8)
        user_prob = 1.0 / (1.0 + math.exp(-user_latent))
        for step in range(obs_per_entity):
            x = user_latent + rng.gauss(0.0, 0.25)
            label = 1 if rng.random() < user_prob else 0
            records.append(SampleRecord(rid, f"user_{eid:03d}", day=step * 7 + rng.randint(0, 2), x=x, label=label))
            rid += 1
    return records


def stratified_split(
    records: list[SampleRecord], val_ratio: float = 0.2, test_ratio: float = 0.2, seed: int = 42
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    rng = random.Random(seed)
    by_label: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_label[rec.label].append(rec)
    train: list[SampleRecord] = []
    val: list[SampleRecord] = []
    test: list[SampleRecord] = []
    for lbl in sorted(by_label):
        items = list(by_label[lbl])
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])
    return train, val, test


def group_split(
    records: list[SampleRecord], val_ratio: float = 0.2, test_ratio: float = 0.2, seed: int = 42
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    rng = random.Random(seed)
    entities = sorted({r.entity_id for r in records})
    rng.shuffle(entities)
    n = len(entities)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    test_ids = set(entities[:n_test])
    val_ids = set(entities[n_test : n_test + n_val])
    train = [r for r in records if r.entity_id not in test_ids and r.entity_id not in val_ids]
    val = [r for r in records if r.entity_id in val_ids]
    test = [r for r in records if r.entity_id in test_ids]
    return train, val, test


def temporal_split(
    records: list[SampleRecord], val_ratio: float = 0.2, test_ratio: float = 0.2
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    ordered = sorted(records, key=lambda r: (r.day, r.row_id))
    n = len(ordered)
    i_val = int(n * (1.0 - val_ratio - test_ratio))
    i_test = int(n * (1.0 - test_ratio))
    return ordered[:i_val], ordered[i_val:i_test], ordered[i_test:]


def assert_leakage_free(
    train: list[SampleRecord],
    val: list[SampleRecord],
    test: list[SampleRecord],
    check_groups: bool = True,
    check_time: bool = False,
) -> None:
    if check_groups:
        tr_g = {r.entity_id for r in train}
        va_g = {r.entity_id for r in val}
        te_g = {r.entity_id for r in test}
        if (tr_g & va_g) or (tr_g & te_g) or (va_g & te_g):
            raise AssertionError("Group leakage detected across splits!")
    if check_time:
        max_tr = max(r.day for r in train)
        min_va = min(r.day for r in val)
        max_va = max(r.day for r in val)
        min_te = min(r.day for r in test)
        if max_tr > min_va or max_va > min_te:
            raise AssertionError("Temporal look-ahead leakage detected!")


def evaluate_nearest_entity_memorizer(
    train: list[SampleRecord], test: list[SampleRecord]
) -> float:
    """Demonstrates how random splitting lets a model memorize user IDs instead of generalizing."""
    user_majority: dict[str, int] = {}
    grouped: dict[str, list[int]] = defaultdict(list)
    for r in train:
        grouped[r.entity_id].append(r.label)
    for eid, ys in grouped.items():
        user_majority[eid] = 1 if sum(ys) >= len(ys) / 2 else 0

    default_cls = 1 if sum(r.label for r in train) >= len(train) / 2 else 0
    correct = 0
    for r in test:
        pred = user_majority.get(r.entity_id, default_cls)
        if pred == r.label:
            correct += 1
    return round(correct / len(test), 4)


def fit_train_only_zscore(train_vals: list[float], test_vals: list[float]) -> tuple[float, float, list[float], list[float]]:
    mu = statistics.mean(train_vals)
    sd = statistics.pstdev(train_vals) or 1.0
    return mu, sd, [(v - mu) / sd for v in train_vals], [(v - mu) / sd for v in test_vals]


def main() -> int:
    records = generate_grouped_records(n_entities=90, obs_per_entity=5, seed=42)

    # 1. Leaky random/stratified split across repeated users
    tr_s, va_s, te_s = stratified_split(records)
    leaky_overlap = len({r.entity_id for r in tr_s} & {r.entity_id for r in te_s})
    leaky_acc = evaluate_nearest_entity_memorizer(tr_s, te_s)

    # 2. Group-safe split
    tr_g, va_g, te_g = group_split(records)
    assert_leakage_free(tr_g, va_g, te_g, check_groups=True)
    safe_overlap = len({r.entity_id for r in tr_g} & {r.entity_id for r in te_g})
    honest_acc = evaluate_nearest_entity_memorizer(tr_g, te_g)

    # 3. Temporal split
    tr_t, va_t, te_t = temporal_split(records)
    assert_leakage_free(tr_t, va_t, te_t, check_groups=False, check_time=True)

    # 4. Train-only scaling check
    mu_tr, sd_tr, tr_z, te_z = fit_train_only_zscore([r.x for r in tr_g], [r.x for r in te_g])

    print(f"Stratified Split (Leaky Entity Overlap={leaky_overlap}) Memorizer Acc : {leaky_acc:.4f}")
    print(f"Group Split      (Safe  Entity Overlap={safe_overlap})  Baseline Acc  : {honest_acc:.4f}")
    print(f"Temporal Split   Max Train Day={max(r.day for r in tr_t)} <= Min Val Day={min(r.day for r in va_t)}")
    print(f"Train-Only Scaler Mean={mu_tr:.4f}, Std={sd_tr:.4f}, TrainZ Mean={statistics.mean(tr_z):.4f}")

    assert leaky_overlap > 0
    assert safe_overlap == 0
    assert abs(statistics.mean(tr_z)) < 1e-9
    print("All dataset splitting and leakage prevention checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
