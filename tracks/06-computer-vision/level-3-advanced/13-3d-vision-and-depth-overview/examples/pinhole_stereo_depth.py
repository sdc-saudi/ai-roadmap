#!/usr/bin/env python3
"""Station 13 Example: 3D vision and depth overview."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def project(self, X: float, Y: float, Z: float) -> tuple[float, float]:
        """Pinhole perspective projection from 3D camera coords (meters) to 2D pixel (u, v)."""
        if Z <= 0.0:
            raise ValueError("Depth Z must be strictly positive.")
        u = self.fx * (X / Z) + self.cx
        v = self.fy * (Y / Z) + self.cy
        return round(u, 4), round(v, 4)

    def backproject(self, u: float, v: float, Z: float) -> tuple[float, float, float]:
        """Recover 3D camera coordinates (X, Y, Z) from pixel (u, v) and depth Z."""
        X = ((u - self.cx) / self.fx) * Z
        Y = ((v - self.cy) / self.fy) * Z
        return round(X, 4), round(Y, 4), round(Z, 4)


def make_rectified_stereo_pair(
    width: int = 36, height: int = 12, true_disparity: int = 5
) -> tuple[list[list[int]], list[list[int]]]:
    """Render rectified left & right grayscale images with textured object shifted by disparity."""
    # Subtle textured background so local 3x3 patches are uniquely matchable
    left = [[((x * 17 + y * 31) % 25) + 10 for x in range(width)] for y in range(height)]
    right = [row[:] for row in left]

    # Object in Left image at x=[15..22), y=[3..9) with distinct internal texture
    def obj_val(dx: int, dy: int) -> int:
        return 140 + ((dx * 29 + dy * 19) % 100)

    for dy in range(6):
        for dx in range(7):
            val = obj_val(dx, dy)
            left[3 + dy][15 + dx] = val
            rx = (15 - true_disparity) + dx
            if 0 <= rx < width:
                right[3 + dy][rx] = val
    return left, right


def stereo_sad_disparity_at(
    left: list[list[int]],
    right: list[list[int]],
    px: int,
    py: int,
    max_disp: int = 12,
    radius: int = 1,
) -> tuple[int, int]:
    """Find horizontal disparity d in [1..max_disp] minimizing 3x3 Sum of Absolute Differences (SAD)."""
    best_d = 1
    best_sad = 10**9
    for d in range(1, max_disp + 1):
        rx_center = px - d
        if rx_center - radius < 0:
            break
        sad = 0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                sad += abs(left[py + dy][px + dx] - right[py + dy][rx_center + dx])
        if sad < best_sad:
            best_sad = sad
            best_d = d
    return best_d, best_sad


def disparity_to_depth(disparity: float, fx: float, baseline_m: float) -> float:
    """Triangulate depth Z = (f * B) / d."""
    if disparity <= 0.0:
        raise ValueError("Disparity must be positive.")
    return round((fx * baseline_m) / disparity, 4)


def main() -> int:
    cam = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    pt3d = (1.2, -0.45, 4.0)
    u, v = cam.project(*pt3d)
    recovered_3d = cam.backproject(u, v, pt3d[2])

    baseline_m = 0.12
    true_disp = 5
    left_img, right_img = make_rectified_stereo_pair(width=36, height=12, true_disparity=true_disp)
    est_disp, min_sad = stereo_sad_disparity_at(left_img, right_img, px=18, py=6, max_disp=12, radius=1)
    est_depth_m = disparity_to_depth(est_disp, fx=cam.fx, baseline_m=baseline_m)

    print(f"Pinhole Projection: 3D={pt3d} -> Pixel=({u}, {v}) -> Backproject={recovered_3d}")
    print(f"Stereo Block Match: true_d={true_disp} | est_d={est_disp} (SAD={min_sad}) -> Z={est_depth_m} m")

    assert all(abs(a - b) < 1e-4 for a, b in zip(pt3d, recovered_3d))
    assert est_disp == 5 and min_sad == 0
    assert est_depth_m == 12.0  # (500 * 0.12) / 5 = 12.0 meters
    print("Station 13 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
