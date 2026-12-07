#!/usr/bin/env python3
"""Station 15 Example: Automated DL pathology detector (dead ReLU, gradient explosion/vanishing) & input saliency."""

from __future__ import annotations

import math


def audit_training_health(
    layer_grads: dict[str, list[float]],
    relu_activations: list[list[float]],
    loss_value: float,
) -> dict[str, object]:
    """Diagnose common deep learning failure modes from telemetry snapshots."""
    alerts: list[str] = []
    if not math.isfinite(loss_value):
        alerts.append("CRITICAL_NAN_INF_LOSS")

    grad_norms = {}
    for name, grads in layer_grads.items():
        if any(not math.isfinite(g) for g in grads):
            alerts.append(f"NON_FINITE_GRAD:{name}")
            grad_norms[name] = float("nan")
            continue
        norm = math.sqrt(sum(g * g for g in grads))
        grad_norms[name] = round(norm, 6)
        if norm < 1e-6:
            alerts.append(f"VANISHING_GRAD:{name}")
        elif norm > 50.0:
            alerts.append(f"EXPLODING_GRAD:{name}")

    # Dead ReLU detection across a batch of hidden activations
    n_neurons = len(relu_activations[0])
    dead_neurons = 0
    for j in range(n_neurons):
        if all(sample[j] <= 0.0 for sample in relu_activations):
            dead_neurons += 1
    dead_ratio = dead_neurons / n_neurons
    if dead_ratio >= 0.4:
        alerts.append(f"DEAD_RELU_SPIKE:{dead_ratio:.0%}")

    return {"status": "HEALTHY" if not alerts else "ISSUES_FOUND", "grad_norms": grad_norms, "dead_relu_ratio": dead_ratio, "alerts": alerts}


def input_gradient_saliency(x: list[float], W1: list[list[float]], b1: list[float], W2: list[float]) -> list[float]:
    """Compute exact |dScore / dx_j| attribution for each input feature through ReLU hidden layer."""
    z1 = [sum(W1[i][j] * x[j] for j in range(len(x))) + b1[i] for i in range(len(W1))]
    dz1 = [W2[i] * (1.0 if z1[i] > 0.0 else 0.0) for i in range(len(W1))]
    saliency = [abs(sum(dz1[i] * W1[i][j] for i in range(len(W1)))) for j in range(len(x))]
    total = sum(saliency) or 1.0
    return [round(s / total, 4) for s in saliency]


def main() -> int:
    healthy = audit_training_health(
        layer_grads={"layer1": [0.12, -0.08, 0.05], "layer2": [0.3, -0.25]},
        relu_activations=[[0.5, 0.0, 0.8, 0.1], [0.0, 0.4, 0.2, 0.0]],
        loss_value=0.42,
    )
    broken = audit_training_health(
        layer_grads={"layer1": [1e-8, -2e-8], "layer2": [65.0, -40.0]},
        relu_activations=[[0.0, 0.0, 0.3, 0.0], [0.0, 0.0, 0.1, 0.0]],
        loss_value=12.4,
    )
    print("Healthy Check:", healthy)
    print("Broken Check :", broken)

    # Saliency attribution: feature 1 should dominate prediction score
    W1 = [[0.2, 2.5, 0.05, 0.1], [0.1, -1.8, 0.0, -0.05]]
    b1 = [0.0, 2.0]
    W2 = [1.5, -1.0]
    sal = input_gradient_saliency([0.4, 1.2, 0.9, -0.3], W1, b1, W2)
    print("Normalized Input Feature Saliency |dScore/dx|:", sal)

    assert healthy["status"] == "HEALTHY"
    assert "VANISHING_GRAD:layer1" in broken["alerts"]
    assert "EXPLODING_GRAD:layer2" in broken["alerts"]
    assert "DEAD_RELU_SPIKE:75%" in broken["alerts"]
    assert sal.index(max(sal)) == 1
    print("All Station 15 debugging & interpretability checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
