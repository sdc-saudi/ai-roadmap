#!/usr/bin/env python3
"""Station 08 Example: Vanilla RNN vs GRU gating and vanishing gradient demonstration."""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def vanilla_rnn_gradient_decay(seq_len: int, w_hh: float = 0.5, preact: float = 0.3) -> float:
    """Upper-bound gradient norm |dh_T / dh_0| = prod_{t=1..T} |(1 - tanh^2(preact)) * w_hh|."""
    local_deriv = (1.0 - math.tanh(preact) ** 2) * abs(w_hh)
    return local_deriv ** seq_len


class SimpleGRUCell:
    """Scalar/vector GRU cell demonstrating update gate z_t preserving memory across long gaps."""

    def __init__(self, w_z: float, u_z: float, b_z: float, w_r: float, u_r: float, b_r: float, w_h: float, u_h: float) -> None:
        self.w_z, self.u_z, self.b_z = w_z, u_z, b_z
        self.w_r, self.u_r, self.b_r = w_r, u_r, b_r
        self.w_h, self.u_h = w_h, u_h

    def step(self, x_t: float, h_prev: float) -> tuple[float, float, float]:
        z_t = sigmoid(self.w_z * x_t + self.u_z * h_prev + self.b_z)
        r_t = sigmoid(self.w_r * x_t + self.u_r * h_prev + self.b_r)
        h_tilde = math.tanh(self.w_h * x_t + self.u_h * (r_t * h_prev))
        # When z_t -> 0, h_t = h_prev (gradient highway!)
        h_t = (1.0 - z_t) * h_prev + z_t * h_tilde
        return h_t, z_t, r_t


def pad_and_mask(sequences: list[list[int]], pad_id: int = 0) -> tuple[list[list[int]], list[list[int]]]:
    max_len = max(len(s) for s in sequences)
    padded = [s + [pad_id] * (max_len - len(s)) for s in sequences]
    mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in sequences]
    return padded, mask


def main() -> int:
    print("Vanishing Gradient across Sequence Length (Vanilla RNN, w_hh=0.6):")
    for T in [5, 15, 30, 50]:
        grad_mag = vanilla_rnn_gradient_decay(T, w_hh=0.6)
        print(f"  T={T:2d} -> |dh_T/dh_0| = {grad_mag:.3e}")

    # GRU carrying an initial cue across 30 irrelevant zero-noise steps (z_t stays near 0)
    gru = SimpleGRUCell(w_z=6.5, u_z=0.0, b_z=-6.0, w_r=1.0, u_r=1.0, b_r=0.0, w_h=3.0, u_h=0.5)
    h = 0.0
    h, z0, _ = gru.step(1.0, h)  # Strong signal at t=0 -> high z_t opens write gate
    for _ in range(30):
        h, z_idle, _ = gru.step(0.0, h)  # Irrelevant steps -> z_t near 0 preserves h
    print(f"\nGRU Memory Retention after 30 idle steps: h_30={h:.4f} (z_write={z0:.3f}, z_idle={z_idle:.3f})")

    padded, mask = pad_and_mask([[4, 9, 2], [7, 1]])
    print("Padded Batch:", padded, "| Attention/Loss Mask:", mask)

    assert vanilla_rnn_gradient_decay(30, w_hh=0.6) < 1e-6
    assert h > 0.55 and z0 > 0.6 and z_idle < 0.01
    assert mask == [[1, 1, 1], [1, 1, 0]]
    print("All Station 08 sequence model checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
