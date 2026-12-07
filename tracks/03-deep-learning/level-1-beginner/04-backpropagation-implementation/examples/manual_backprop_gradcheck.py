#!/usr/bin/env python3
"""Station 04 Example: Manual matrix-style forward/backward pass + finite-difference gradient check."""

from __future__ import annotations

import math
import random


def softmax_probs(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


class ManualTwoLayerNet:
    """Explicit cache-based backprop through Linear -> ReLU -> Linear -> Softmax+CE."""

    def __init__(self, in_d: int, hid_d: int, out_d: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.W1 = [[rng.gauss(0.0, math.sqrt(2.0 / in_d)) for _ in range(in_d)] for _ in range(hid_d)]
        self.b1 = [0.0] * hid_d
        self.W2 = [[rng.gauss(0.0, math.sqrt(1.0 / hid_d)) for _ in range(hid_d)] for _ in range(out_d)]
        self.b2 = [0.0] * out_d

    def forward_loss(self, x: list[float], target: int) -> tuple[float, dict]:
        z1 = [sum(self.W1[i][j] * x[j] for j in range(len(x))) + self.b1[i] for i in range(len(self.W1))]
        h1 = [v if v > 0.0 else 0.0 for v in z1]
        logits = [sum(self.W2[k][i] * h1[i] for i in range(len(h1))) + self.b2[k] for k in range(len(self.W2))]
        probs = softmax_probs(logits)
        loss = -math.log(max(probs[target], 1e-12))
        cache = {"x": x, "z1": z1, "h1": h1, "probs": probs, "target": target}
        return loss, cache

    def backward(self, cache: dict) -> dict[str, list]:
        x, z1, h1, probs, target = cache["x"], cache["z1"], cache["h1"], cache["probs"], cache["target"]
        # dL/dlogits = probs - one_hot(target)
        dlogits = [p - (1.0 if k == target else 0.0) for k, p in enumerate(probs)]

        dW2 = [[dlogits[k] * h1[i] for i in range(len(h1))] for k in range(len(self.W2))]
        db2 = list(dlogits)

        dh1 = [sum(self.W2[k][i] * dlogits[k] for k in range(len(self.W2))) for i in range(len(h1))]
        dz1 = [dh1[i] * (1.0 if z1[i] > 0.0 else 0.0) for i in range(len(z1))]

        dW1 = [[dz1[i] * x[j] for j in range(len(x))] for i in range(len(self.W1))]
        db1 = list(dz1)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def finite_diff_check(net: ManualTwoLayerNet, x: list[float], target: int, eps: float = 1e-6) -> float:
    """Compute maximum relative error across all W1 weights against centered finite differences."""
    _, cache = net.forward_loss(x, target)
    grads = net.backward(cache)
    max_rel_err = 0.0

    for i in range(len(net.W1)):
        for j in range(len(net.W1[i])):
            orig = net.W1[i][j]
            net.W1[i][j] = orig + eps
            loss_plus, _ = net.forward_loss(x, target)
            net.W1[i][j] = orig - eps
            loss_minus, _ = net.forward_loss(x, target)
            net.W1[i][j] = orig

            num_g = (loss_plus - loss_minus) / (2.0 * eps)
            ana_g = grads["W1"][i][j]
            denom = max(1e-8, abs(num_g) + abs(ana_g))
            rel_err = abs(num_g - ana_g) / denom
            max_rel_err = max(max_rel_err, rel_err)
    return max_rel_err


def main() -> int:
    net = ManualTwoLayerNet(in_d=3, hid_d=5, out_d=3, seed=42)
    x = [0.7, -1.1, 0.4]
    target = 2

    max_err = finite_diff_check(net, x, target)
    print(f"Gradient Check Max Relative Error (W1): {max_err:.3e}")
    assert max_err < 1e-7

    # Single-sample gradient descent sanity check
    losses = []
    for _ in range(25):
        loss, cache = net.forward_loss(x, target)
        losses.append(loss)
        grads = net.backward(cache)
        lr = 0.1
        for i in range(len(net.W1)):
            net.b1[i] -= lr * grads["b1"][i]
            for j in range(len(net.W1[i])):
                net.W1[i][j] -= lr * grads["W1"][i][j]
        for k in range(len(net.W2)):
            net.b2[k] -= lr * grads["b2"][k]
            for i in range(len(net.W2[k])):
                net.W2[k][i] -= lr * grads["W2"][k][i]

    print(f"Loss drop after 25 steps: {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0] * 0.1
    print("All Station 04 manual backpropagation checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
