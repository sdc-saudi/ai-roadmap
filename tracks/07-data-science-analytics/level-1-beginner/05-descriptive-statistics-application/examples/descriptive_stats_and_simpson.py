#!/usr/bin/env python3
"""Station 05 Example: Mean vs Median/IQR on Skewed Data & Simpson's Paradox Demonstration."""

from __future__ import annotations

import math
import statistics


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile on sorted values."""
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def summarize_distribution(values: list[float]) -> dict[str, float]:
    """Compute classical and robust descriptive statistics."""
    s = sorted(values)
    med = statistics.median(s)
    q1, q3 = quantile(s, 0.25), quantile(s, 0.75)
    mad = statistics.median([abs(x - med) for x in s])
    trim_k = max(1, int(len(s) * 0.1))
    trimmed = s[trim_k:-trim_k] if len(s) > 2 * trim_k else s
    return {
        "n": float(len(s)),
        "mean": round(statistics.mean(s), 2),
        "trimmed_mean_10": round(statistics.mean(trimmed), 2),
        "median": round(med, 2),
        "std_dev": round(statistics.stdev(s), 2),
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(q3 - q1, 2),
        "mad": round(mad, 2),
        "p90": round(quantile(s, 0.90), 2),
    }


def simpsons_paradox_demo() -> dict[str, object]:
    """Demonstrate reversal of aggregate conversion rate vs segment-level conversion rates."""
    # Campaign A vs Campaign B across Enterprise and SMB leads
    segments = {
        "Enterprise": {"A": (80, 100), "B": (280, 400)},  # A=80.0% > B=70.0%
        "SMB": {"A": (180, 400), "B": (40, 100)},         # A=45.0% > B=40.0%
    }
    seg_rates: dict[str, dict[str, float]] = {}
    totals = {"A": [0, 0], "B": [0, 0]}

    for seg, arms in segments.items():
        seg_rates[seg] = {}
        for arm, (conv, n) in arms.items():
            seg_rates[seg][arm] = round((conv / n) * 100.0, 2)
            totals[arm][0] += conv
            totals[arm][1] += n

    overall = {
        arm: round((conv / n) * 100.0, 2) for arm, (conv, n) in totals.items()
    }
    return {"segments": seg_rates, "overall": overall}


def main() -> int:
    # Right-skewed B2B order values (SAR) with two large enterprise contracts
    order_values = [
        180, 195, 210, 215, 220, 230, 240, 245, 250, 260,
        270, 280, 290, 310, 340, 360, 410, 480, 6200, 11500,
    ]
    summary = summarize_distribution(order_values)
    simpson = simpsons_paradox_demo()

    print("=== Skewed Order Values: Classical vs Robust Stats ===")
    for k, v in summary.items():
        print(f"  {k:<18}: {v}")

    print("\n=== Simpson's Paradox (Campaign A vs B) ===")
    print("  Segment Rates (%):", simpson["segments"])
    print("  Overall Rate  (%):", simpson["overall"])

    assert summary["mean"] > summary["median"] * 3.0
    assert math.isclose(summary["iqr"], summary["q3"] - summary["q1"], rel_tol=1e-6)
    # In BOTH segments, A beats B; yet overall B beats A!
    assert simpson["segments"]["Enterprise"]["A"] > simpson["segments"]["Enterprise"]["B"]
    assert simpson["segments"]["SMB"]["A"] > simpson["segments"]["SMB"]["B"]
    assert simpson["overall"]["B"] > simpson["overall"]["A"]
    print("\nAll descriptive statistics & Simpson's paradox checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
