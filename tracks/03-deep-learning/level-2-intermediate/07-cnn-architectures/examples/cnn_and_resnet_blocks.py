#!/usr/bin/env python3
"""Station 07 Example: Conv2D with stride/padding, MaxPool2D, and ResNet residual skip block."""

from __future__ import annotations


def conv2d(image: list[list[float]], kernel: list[list[float]], stride: int = 1, padding: int = 0) -> list[list[float]]:
    """Single-channel 2D convolution without external tensor libraries."""
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    padded = [[0.0] * (w + 2 * padding) for _ in range(h + 2 * padding)]
    for i in range(h):
        for j in range(w):
            padded[i + padding][j + padding] = image[i][j]

    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (w + 2 * padding - kw) // stride + 1
    out = [[0.0] * out_w for _ in range(out_h)]
    for i in range(out_h):
        for j in range(out_w):
            acc = 0.0
            for ki in range(kh):
                for kj in range(kw):
                    acc += padded[i * stride + ki][j * stride + kj] * kernel[ki][kj]
            out[i][j] = acc
    return out


def max_pool2d(fmap: list[list[float]], pool_size: int = 2) -> list[list[float]]:
    h, w = len(fmap), len(fmap[0])
    out_h, out_w = h // pool_size, w // pool_size
    return [
        [
            max(fmap[i * pool_size + pi][j * pool_size + pj] for pi in range(pool_size) for pj in range(pool_size))
            for j in range(out_w)
        ]
        for i in range(out_h)
    ]


def relu2d(fmap: list[list[float]]) -> list[list[float]]:
    return [[v if v > 0.0 else 0.0 for v in row] for row in fmap]


def residual_block(x: list[list[float]], k1: list[list[float]], k2: list[list[float]]) -> list[list[float]]:
    """ResNet basic block: y = ReLU(Conv2(ReLU(Conv1(x))) + x)."""
    f = relu2d(conv2d(x, k1, stride=1, padding=1))
    f = conv2d(f, k2, stride=1, padding=1)
    added = [[f[i][j] + x[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    return relu2d(added)


def main() -> int:
    # 6x6 synthetic image with a sharp vertical edge in the middle
    img = [
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    ]
    vertical_sobel = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    edges = conv2d(img, vertical_sobel, stride=1, padding=1)
    pooled = max_pool2d(relu2d(edges), pool_size=2)

    print("Conv2D Output Shape (6x6, pad=1, k=3):", (len(edges), len(edges[0])))
    print("Middle Edge Row Response:", edges[2])
    print("MaxPool2D Shape:", (len(pooled), len(pooled[0])), "| Row 1:", pooled[1])

    # ResNet Identity Preservation Test: zero kernels should pass x unchanged (for non-negative x)
    zero_k = [[0.0] * 3 for _ in range(3)]
    res_out = residual_block(img, zero_k, zero_k)
    assert res_out == img
    assert (len(edges), len(edges[0])) == (6, 6)
    assert (len(pooled), len(pooled[0])) == (3, 3)
    assert edges[2][2] == 4.0 and edges[2][3] == 4.0
    print("All Station 07 CNN & ResNet checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
