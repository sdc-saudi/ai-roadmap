#!/usr/bin/env python3
"""Station 01 Example: Reverse-mode scalar/vector autograd engine & tensor broadcasting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


class Value:
    """Scalar node in a dynamic computation graph supporting reverse-mode autodiff."""

    def __init__(self, data: float, _children: tuple["Value", ...] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other: "Value | float") -> "Value":
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other_v.data, (self, other_v), "+")

        def _backward() -> None:
            self.grad += 1.0 * out.grad
            other_v.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: "Value | float") -> "Value":
        return self + other

    def __mul__(self, other: "Value | float") -> "Value":
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other_v.data, (self, other_v), "*")

        def _backward() -> None:
            self.grad += other_v.data * out.grad
            other_v.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: "Value | float") -> "Value":
        return self * other

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: "Value | float") -> "Value":
        return self + (-other)

    def __pow__(self, power: float) -> "Value":
        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward() -> None:
            self.grad += (power * (self.data ** (power - 1.0))) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> list["Value"]:
        """Run topological sort and apply chain rule in reverse order."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
        return topo


@dataclass
class MiniTensor:
    """Lightweight row-major 2D tensor illustrating shape metadata, strides, and broadcasting."""

    data: list[list[float]]
    shape: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        rows = len(self.data)
        cols = len(self.data[0]) if rows > 0 else 0
        if any(len(r) != cols for r in self.data):
            raise ValueError("Ragged rows are not allowed in MiniTensor.")
        self.shape = (rows, cols)

    def matmul(self, other: "MiniTensor") -> "MiniTensor":
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"Incompatible shapes for matmul: {self.shape} @ {other.shape}")
        out = [
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.shape[1]))
                for j in range(other.shape[1])
            ]
            for i in range(self.shape[0])
        ]
        return MiniTensor(out)

    def add_broadcast_bias(self, bias: list[float]) -> "MiniTensor":
        if len(bias) != self.shape[1]:
            raise ValueError(f"Cannot broadcast bias of length {len(bias)} to {self.shape}")
        return MiniTensor([[val + bias[j] for j, val in enumerate(row)] for row in self.data])


def zero_grad(params: list[Value]) -> None:
    """Reset accumulated gradients before the next backward pass."""
    for p in params:
        p.grad = 0.0


def main() -> int:
    # 1. Dynamic autograd graph: y = tanh(w1*x1 + w2*x2 + b)
    x1, x2 = Value(2.0), Value(-1.5)
    w1, w2, b = Value(0.8), Value(-0.4), Value(0.25)
    raw = w1 * x1 + w2 * x2 + b
    out = raw.tanh()
    topo = out.backward()

    print(f"Forward output : {out.data:.6f} (graph nodes={len(topo)})")
    print(f"Gradients      : dw1={w1.grad:.6f}, dw2={w2.grad:.6f}, db={b.grad:.6f}")

    # Numerical check for dw1
    eps = 1e-6
    num_dw1 = (math.tanh((0.8 + eps) * 2.0 + (-0.4) * (-1.5) + 0.25) - math.tanh((0.8 - eps) * 2.0 + (-0.4) * (-1.5) + 0.25)) / (2 * eps)
    assert abs(w1.grad - num_dw1) < 1e-7

    # 2. Gradient accumulation pitfall demo
    old_grad = w1.grad
    (w1 * Value(3.0)).backward()
    accumulated = w1.grad
    zero_grad([w1, w2, b])
    print(f"Accumulation check -> before zero_grad={accumulated:.4f} (was {old_grad:.4f}), after zero_grad={w1.grad:.4f}")
    assert abs(accumulated - (old_grad + 3.0)) < 1e-9
    assert w1.grad == 0.0

    # 3. 2D Tensor matmul + bias broadcasting
    X = MiniTensor([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0]])
    W = MiniTensor([[0.2, -0.5], [0.4, 0.1], [-0.3, 0.6]])
    Z = X.matmul(W).add_broadcast_bias([0.1, -0.2])
    print(f"Matmul+Bias shape={Z.shape}, values={[[round(v, 3) for v in r] for r in Z.data]}")
    assert Z.shape == (2, 2)
    print("All Station 01 tensor & autodiff checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
