#!/usr/bin/env python3
"""Station 03 Example: Automated Data Profiler, Cleaner, Deduplicator, and IQR Outlier Flagger."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import datetime

RAW_CSV = """order_id,customer_id,order_date,amount_raw,qty,city
ORD-1001,C01,2025-02-01,"1,250.50 SAR",2,riyadh
ORD-1002,C02,02/02/2025,450,1,Jeddah
ORD-1002,C02,2025/02/02,480.00 SAR,1,Jeddah
ORD-1003,C03,2025-02-03,N/A,1,Dammam
ORD-1004,C04,2025-02-04,320.00,-1,Khobar
ORD-1005,C05,2025-02-05,510.00,2,Riyadh
ORD-1006,C06,2025-02-06,390.00,1,jeddah
ORD-1007,C07,2025-02-07,420.00,1,RIYADH
ORD-1008,C08,2025-02-08,9800.00 SAR,1,Riyadh
"""

MISSING_TOKENS = {"", "na", "n/a", "null", "none"}


@dataclass(frozen=True)
class CleanOrder:
    order_id: str
    customer_id: str
    order_date: str
    amount_sar: float
    qty: int
    city: str
    is_outlier: bool = False


def parse_date_iso(raw: str) -> str | None:
    text = raw.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse_amount(raw: str) -> float | None:
    cleaned = raw.strip()
    if cleaned.lower() in MISSING_TOKENS:
        return None
    numeric = re.sub(r"[^0-9.\-]", "", cleaned)
    if not numeric:
        return None
    return float(numeric)


def profile_raw_rows(rows: list[dict[str, str]]) -> dict[str, object]:
    """Compute pre-cleaning column null rates and duplicate order_id count."""
    total = len(rows)
    seen_ids: set[str] = set()
    duplicates = 0
    null_counts = {col: 0 for col in rows[0]} if rows else {}
    for row in rows:
        oid = row["order_id"].strip()
        if oid in seen_ids:
            duplicates += 1
        seen_ids.add(oid)
        for col, val in row.items():
            if val.strip().lower() in MISSING_TOKENS:
                null_counts[col] += 1
    return {
        "row_count": total,
        "duplicate_order_ids": duplicates,
        "null_counts": null_counts,
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def clean_and_flag(rows: list[dict[str, str]]) -> tuple[list[CleanOrder], list[dict[str, str]]]:
    """Deduplicate (latest wins), coerce types, quarantine invalid rows, and flag IQR outliers."""
    deduped: dict[str, dict[str, str]] = {}
    for row in rows:
        deduped[row["order_id"].strip()] = row  # Latest record overwrites earlier duplicate

    clean: list[CleanOrder] = []
    quarantine: list[dict[str, str]] = []

    for row in deduped.values():
        iso_date = parse_date_iso(row["order_date"])
        amt = parse_amount(row["amount_raw"])
        try:
            qty = int(row["qty"].strip())
        except ValueError:
            qty = -999

        if iso_date is None or amt is None or amt <= 0 or qty <= 0:
            quarantine.append({**row, "reason": "invalid_or_missing_field"})
            continue

        clean.append(
            CleanOrder(
                order_id=row["order_id"].strip(),
                customer_id=row["customer_id"].strip(),
                order_date=iso_date,
                amount_sar=round(amt, 2),
                qty=qty,
                city=row["city"].strip().title(),
            )
        )

    amounts = sorted(o.amount_sar for o in clean)
    q1 = _quantile(amounts, 0.25)
    q3 = _quantile(amounts, 0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr

    flagged = [
        CleanOrder(
            order_id=o.order_id,
            customer_id=o.customer_id,
            order_date=o.order_date,
            amount_sar=o.amount_sar,
            qty=o.qty,
            city=o.city,
            is_outlier=o.amount_sar > upper_fence,
        )
        for o in clean
    ]
    return flagged, quarantine


def main() -> int:
    raw_rows = list(csv.DictReader(io.StringIO(RAW_CSV.strip())))
    before_profile = profile_raw_rows(raw_rows)
    clean_rows, quarantine = clean_and_flag(raw_rows)

    print("=== Profile BEFORE Cleaning ===")
    print(" ", before_profile)
    print("\n=== Cleaned & Flagged Orders ===")
    for order in clean_rows:
        print(" ", order)
    print("\n=== Quarantined Rows (Preserved for Audit) ===")
    for q in quarantine:
        print(" ", q)

    assert before_profile["row_count"] == 9
    assert before_profile["duplicate_order_ids"] == 1
    assert len(clean_rows) == 6
    assert len(quarantine) == 2
    assert any(o.order_id == "ORD-1002" and o.amount_sar == 480.0 for o in clean_rows)
    assert [o.order_id for o in clean_rows if o.is_outlier] == ["ORD-1008"]
    print("\nAll data cleaning & profiling checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
