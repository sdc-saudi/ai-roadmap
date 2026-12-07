#!/usr/bin/env python3
"""Station 04 Example: Univariate & Bivariate EDA Profiler with Terminal Unicode Charts."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


@dataclass(frozen=True)
class LearnerRecord:
    learner_id: int
    city: str
    study_hours_wk: float
    sessions_wk: int
    completion_pct: float


def generate_eda_dataset(seed: int = 42, n: int = 120) -> list[LearnerRecord]:
    """Generate a reproducible learning engagement dataset with realistic city variation."""
    rng = random.Random(seed)
    cities = [("Riyadh", 6.5), ("Jeddah", 5.4), ("Dammam", 5.8), ("Madinah", 4.9)]
    records: list[LearnerRecord] = []
    for i in range(1, n + 1):
        city, base_hrs = cities[i % len(cities)]
        hours = max(0.5, round(rng.gauss(base_hrs, 2.1), 2))
        sessions = max(1, int(round(hours * 1.15 + rng.gauss(0, 0.8))))
        comp = min(100.0, max(5.0, round(18.0 + 7.4 * hours + rng.gauss(0, 8.5), 1)))
        records.append(LearnerRecord(i, city, hours, sessions, comp))
    return records


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    """Calculate Pearson correlation coefficient r in pure stdlib."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (den_x * den_y), 4) if den_x and den_y else 0.0


def render_bar_chart(title: str, items: list[tuple[str, float]], width: int = 28) -> str:
    """Render clean horizontal bar chart using Unicode blocks."""
    max_val = max(v for _, v in items) or 1.0
    lines = [f"📊 {title}"]
    for label, val in items:
        bar_len = int(round((val / max_val) * width))
        lines.append(f"  {label:<12} | {'█' * bar_len:<{width}} {val:.1f}")
    return "\n".join(lines)


def render_histogram(title: str, values: list[float], bins: int = 5) -> str:
    """Render binned frequency histogram in terminal text."""
    lo, hi = min(values), max(values)
    step = (hi - lo) / bins if hi > lo else 1.0
    counts = [0] * bins
    for v in values:
        idx = min(bins - 1, int((v - lo) / step))
        counts[idx] += 1
    max_c = max(counts) or 1
    lines = [f"📈 {title}"]
    for b in range(bins):
        b_lo = lo + b * step
        b_hi = lo + (b + 1) * step
        bar = "▓" * int(round((counts[b] / max_c) * 24))
        lines.append(f"  [{b_lo:>5.1f} - {b_hi:>5.1f}] | {bar:<24} ({counts[b]})")
    return "\n".join(lines)


def render_sparkline(values: list[float]) -> str:
    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    return "".join(
        SPARK_BLOCKS[min(len(SPARK_BLOCKS) - 1, int((v - lo) / span * (len(SPARK_BLOCKS) - 1)))]
        for v in values
    )


def main() -> int:
    data = generate_eda_dataset(seed=42, n=120)
    hours = [r.study_hours_wk for r in data]
    comp = [r.completion_pct for r in data]
    sessions = [float(r.sessions_wk) for r in data]

    r_hrs_comp = pearson_corr(hours, comp)
    r_sess_comp = pearson_corr(sessions, comp)

    by_city: dict[str, list[float]] = {}
    for rec in data:
        by_city.setdefault(rec.city, []).append(rec.completion_pct)
    city_avgs = sorted(
        ((c, statistics.mean(vals)) for c, vals in by_city.items()),
        key=lambda x: x[1],
        reverse=True,
    )

    weekly_engagement = [48.2, 51.0, 53.6, 52.1, 58.4, 61.9, 64.5, 67.8]

    print(f"Dataset rows: {len(data)}")
    print(f"Pearson r(study_hours, completion): {r_hrs_comp}")
    print(f"Pearson r(sessions, completion)   : {r_sess_comp}\n")
    print(render_bar_chart("Average Completion % by City", city_avgs))
    print()
    print(render_histogram("Distribution of Weekly Study Hours", hours, bins=5))
    print(f"\nWeekly Engagement Sparkline: {render_sparkline(weekly_engagement)} (48.2% -> 67.8%)")

    assert len(data) == 120
    assert r_hrs_comp > 0.70
    assert city_avgs[0][0] == "Riyadh"
    assert len(render_sparkline(weekly_engagement)) == len(weekly_engagement)
    print("\nAll EDA & visualization checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
