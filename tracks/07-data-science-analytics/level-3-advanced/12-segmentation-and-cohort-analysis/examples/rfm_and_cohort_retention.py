#!/usr/bin/env python3
"""Station 12 Example: RFM Customer Segmentation & Monthly Cohort Retention Matrix."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TxEvent:
    customer_id: str
    signup_month: str  # YYYY-MM
    tx_month: str      # YYYY-MM
    days_since_last: int
    amount_sar: float


def month_diff(start_ym: str, end_ym: str) -> int:
    y1, m1 = map(int, start_ym.split("-"))
    y2, m2 = map(int, end_ym.split("-"))
    return (y2 - y1) * 12 + (m2 - m1)


def generate_customer_events(seed: int = 42, n_customers: int = 240) -> list[TxEvent]:
    """Simulate 6 months of cohort signups and repeat purchases with realistic decay."""
    rng = random.Random(seed)
    months = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
    events: list[TxEvent] = []
    for cid_num in range(1, n_customers + 1):
        cid = f"CUST-{cid_num:03d}"
        cohort_idx = (cid_num - 1) % 5  # Cohorts Jan..May
        cohort_m = months[cohort_idx]
        # Later cohorts improved onboarding retention
        base_ret = 0.45 + 0.06 * cohort_idx
        tier_mult = 1.6 if cid_num % 5 == 0 else 1.0

        # M0 acquisition transaction
        events.append(TxEvent(cid, cohort_m, cohort_m, (5 - cohort_idx) * 30 + rng.randint(1, 28), round(rng.uniform(180, 480) * tier_mult, 2)))
        for offset in range(1, 6 - cohort_idx):
            if rng.random() < max(0.18, base_ret - 0.08 * (offset - 1)):
                tx_m = months[cohort_idx + offset]
                days_ago = (5 - (cohort_idx + offset)) * 30 + rng.randint(1, 25)
                events.append(TxEvent(cid, cohort_m, tx_m, days_ago, round(rng.uniform(150, 520) * tier_mult, 2)))
    return events


def build_cohort_retention_matrix(events: list[TxEvent]) -> dict[str, dict[int, float]]:
    """Compute M0..M5 percentage retention per signup cohort."""
    cohort_users: dict[str, set[str]] = {}
    cohort_offset_users: dict[tuple[str, int], set[str]] = {}
    for ev in events:
        cohort_users.setdefault(ev.signup_month, set()).add(ev.customer_id)
        offset = month_diff(ev.signup_month, ev.tx_month)
        cohort_offset_users.setdefault((ev.signup_month, offset), set()).add(ev.customer_id)

    matrix: dict[str, dict[int, float]] = {}
    for cohort in sorted(cohort_users):
        base_n = len(cohort_users[cohort])
        matrix[cohort] = {}
        max_off = month_diff(cohort, "2025-06")
        for off in range(max_off + 1):
            active_n = len(cohort_offset_users.get((cohort, off), set()))
            matrix[cohort][off] = round((active_n / base_n) * 100.0, 1)
    return matrix


def score_rfm_segments(events: list[TxEvent]) -> dict[str, dict[str, object]]:
    """Score customers into quintiles (1-5) for Recency, Frequency, Monetary and map segments."""
    per_cust: dict[str, dict[str, float]] = {}
    for ev in events:
        slot = per_cust.setdefault(ev.customer_id, {"recency": 9999.0, "freq": 0.0, "monetary": 0.0})
        slot["recency"] = min(slot["recency"], float(ev.days_since_last))
        slot["freq"] += 1.0
        slot["monetary"] += ev.amount_sar

    cids = list(per_cust.keys())
    n = len(cids)

    def _quintile_map(key: str, reverse: bool) -> dict[str, int]:
        ordered = sorted(cids, key=lambda c: per_cust[c][key], reverse=reverse)
        return {c: min(5, 1 + (rank * 5) // n) for rank, c in enumerate(ordered)}

    # Lower recency days -> higher score (reverse=True sorts highest days first -> score 1)
    r_score = _quintile_map("recency", reverse=True)
    f_score = _quintile_map("freq", reverse=False)
    m_score = _quintile_map("monetary", reverse=False)

    segments: dict[str, dict[str, object]] = {}
    for cid in cids:
        r, f, m = r_score[cid], f_score[cid], m_score[cid]
        if r >= 4 and f >= 4 and m >= 4:
            seg = "Champions"
        elif f >= 3 and r >= 3:
            seg = "Loyal"
        elif r <= 2 and m >= 3:
            seg = "At Risk"
        elif r >= 4 and f <= 2:
            seg = "New Promising"
        else:
            seg = "Hibernating"
        s = segments.setdefault(seg, {"customers": 0, "total_ltv_sar": 0.0})
        s["customers"] = int(s["customers"]) + 1
        s["total_ltv_sar"] = round(float(s["total_ltv_sar"]) + per_cust[cid]["monetary"], 2)
    return segments


def main() -> int:
    events = generate_customer_events(seed=42, n_customers=240)
    cohort_matrix = build_cohort_retention_matrix(events)
    rfm_summary = score_rfm_segments(events)

    print("=== Monthly Cohort Retention Matrix (%) ===")
    for cohort, row in cohort_matrix.items():
        cells = " | ".join(f"M{k}:{v:>5.1f}%" for k, v in row.items())
        print(f"  {cohort} -> {cells}")

    print("\n=== RFM Customer Segments ===")
    for seg, stats in sorted(rfm_summary.items(), key=lambda x: float(x[1]["total_ltv_sar"]), reverse=True):
        print(f"  {seg:<14} | Customers: {stats['customers']:>3} | Total LTV: {stats['total_ltv_sar']:>10,.2f} SAR")

    assert all(row[0] == 100.0 for row in cohort_matrix.values())
    assert sum(int(s["customers"]) for s in rfm_summary.values()) == 240
    assert "Champions" in rfm_summary and "At Risk" in rfm_summary
    print("\nAll RFM segmentation & cohort retention checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
