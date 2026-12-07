#!/usr/bin/env python3
"""Station 19 Example: Production Model Validation — PSI Data Drift & Champion-Challenger Shadow Gate."""

from __future__ import annotations

import math
import random
import statistics


def population_stability_index(expected: list[float], actual: list[float], n_bins: int = 5) -> float:
    """Compute PSI comparing reference training feature distribution against live traffic."""
    if not expected or not actual or n_bins <= 0:
        raise ValueError("expected and actual must be non-empty and n_bins > 0.")
    lo, hi = min(expected), max(expected)
    if lo == hi:
        return 0.0
    step = (hi - lo) / n_bins
    eps = 1e-4

    def _bin_props(vals: list[float]) -> list[float]:
        counts = [0] * n_bins
        for v in vals:
            idx = int((v - lo) / step)
            idx = max(0, min(n_bins - 1, idx))
            counts[idx] += 1
        n = len(vals)
        return [max(eps, c / n) for c in counts]

    e_props = _bin_props(expected)
    a_props = _bin_props(actual)
    psi = sum((a - e) * math.log(a / e) for e, a in zip(e_props, a_props))
    return round(psi, 4)


def two_sample_ks_stat(sample_a: list[float], sample_b: list[float]) -> float:
    if not sample_a or not sample_b:
        raise ValueError("Both sample_a and sample_b must be non-empty.")
    combined = sorted(set(sample_a + sample_b))
    na, nb = len(sample_a), len(sample_b)
    sa, sb = sorted(sample_a), sorted(sample_b)
    ia = ib = 0
    max_diff = 0.0
    for val in combined:
        while ia < na and sa[ia] <= val:
            ia += 1
        while ib < nb and sb[ib] <= val:
            ib += 1
        max_diff = max(max_diff, abs((ia / na) - (ib / nb)))
    return round(max_diff, 4)


def shadow_promotion_gate(
    champ_acc: float,
    chall_acc: float,
    chall_p95_ms: float,
    max_psi: float,
    latency_slo_ms: float = 20.0,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if max_psi >= 0.25:
        reasons.append(f"Critical feature drift detected (PSI={max_psi:.3f} >= 0.25)")
    if chall_acc < champ_acc + 0.01:
        reasons.append(f"Challenger ({chall_acc:.3f}) did not beat Champion ({champ_acc:.3f}) by >= +1%")
    if chall_p95_ms > latency_slo_ms:
        reasons.append(f"Challenger p95 latency ({chall_p95_ms:.1f}ms) breached SLO ({latency_slo_ms}ms)")
    return ("PROMOTE" if not reasons else "REJECT"), reasons


def main() -> int:
    rng = random.Random(42)
    train_feat = [rng.gauss(50.0, 10.0) for _ in range(400)]
    stable_prod = [rng.gauss(50.5, 10.2) for _ in range(400)]
    drifted_prod = [rng.gauss(66.0, 12.0) for _ in range(400)]

    psi_stable = population_stability_index(train_feat, stable_prod, n_bins=6)
    psi_drifted = population_stability_index(train_feat, drifted_prod, n_bins=6)
    ks_stable = two_sample_ks_stat(train_feat, stable_prod)
    ks_drifted = two_sample_ks_stat(train_feat, drifted_prod)

    dec_ok, reasons_ok = shadow_promotion_gate(champ_acc=0.84, chall_acc=0.87, chall_p95_ms=11.5, max_psi=psi_stable)
    dec_drift, reasons_drift = shadow_promotion_gate(champ_acc=0.84, chall_acc=0.87, chall_p95_ms=11.5, max_psi=psi_drifted)

    print(f"Stable Production  -> PSI={psi_stable:.4f}, KS={ks_stable:.4f} | Shadow Decision={dec_ok}")
    print(f"Drifted Production -> PSI={psi_drifted:.4f}, KS={ks_drifted:.4f} | Shadow Decision={dec_drift} ({reasons_drift})")

    assert psi_stable < 0.10 and ks_stable < 0.12
    assert psi_drifted >= 0.25 and ks_drifted > 0.40
    assert dec_ok == "PROMOTE" and dec_drift == "REJECT"
    print("All production drift and champion-challenger validation checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
