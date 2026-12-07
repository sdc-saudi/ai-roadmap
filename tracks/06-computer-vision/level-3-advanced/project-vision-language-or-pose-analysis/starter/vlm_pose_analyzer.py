#!/usr/bin/env python3
"""Starter implementation for Level 3 Capstone: Vision-Language & Pose Analysis Project."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class SkeletonFrame:
    frame_id: int
    gt_label: str
    shoulder: Point
    elbow: Point
    wrist: Point
    hip: Point
    knee: Point
    ankle: Point


def l2_norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / max(1e-9, n) for x in v]


def angle_deg(a: Point, b: Point, c: Point) -> float:
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    m1, m2 = math.hypot(*v1), math.hypot(*v2)
    if m1 < 1e-9 or m2 < 1e-9:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)))
    return math.degrees(math.acos(cos_val))


def encode_pose_embedding(fr: SkeletonFrame) -> tuple[list[float], float, float]:
    """Encode pose geometry into 3D unit vector: [upright_legs, deep_squat, raised_arms]."""
    knee_ang = angle_deg(fr.hip, fr.knee, fr.ankle)
    elbow_ang = angle_deg(fr.shoulder, fr.elbow, fr.wrist)
    wrist_up = 1.0 if fr.wrist[1] < fr.shoulder[1] else -0.5

    upright_score = 1.0 if knee_ang > 145.0 else -0.6
    squat_score = 1.2 if knee_ang < 115.0 else -0.8
    arms_score = 1.2 if (wrist_up > 0 and elbow_ang > 135.0) else -0.7
    return l2_norm([upright_score, squat_score, arms_score]), knee_ang, elbow_ang


TEXT_TO_VEC: dict[str, list[float]] = {
    "person standing upright": l2_norm([1.0, -0.8, -0.7]),
    "person performing deep squat": l2_norm([-0.6, 1.2, -0.7]),
    "person raising both arms": l2_norm([0.8, -0.8, 1.2]),
}

LABEL_TO_QUERY = {
    "standing": "person standing upright",
    "squat": "person performing deep squat",
    "arms_up": "person raising both arms",
}


def match_pose_to_query(fr: SkeletonFrame) -> tuple[str, float]:
    p_emb, _, _ = encode_pose_embedding(fr)
    best_q = ""
    best_sim = -1.0
    for query, t_emb in TEXT_TO_VEC.items():
        sim = sum(a * b for a, b in zip(p_emb, t_emb))
        if sim > best_sim:
            best_sim, best_q = sim, query
    return best_q, round(best_sim, 4)


def add_keypoint_jitter(seq: list[SkeletonFrame], jitter_px: float, seed: int = 42) -> list[SkeletonFrame]:
    rng = random.Random(seed)
    def j(pt: Point) -> Point:
        return (pt[0] + rng.uniform(-jitter_px, jitter_px), pt[1] + rng.uniform(-jitter_px, jitter_px))

    return [
        SkeletonFrame(fr.frame_id, fr.gt_label, j(fr.shoulder), j(fr.elbow), j(fr.wrist), j(fr.hip), j(fr.knee), j(fr.ankle))
        for fr in seq
    ]


def build_sequence() -> list[SkeletonFrame]:
    st = lambda i: SkeletonFrame(i, "standing", (100, 50), (120, 80), (125, 110), (100, 110), (102, 160), (100, 210))
    sq = lambda i: SkeletonFrame(i, "squat", (100, 90), (120, 120), (130, 145), (100, 150), (138, 165), (100, 210))
    up = lambda i: SkeletonFrame(i, "arms_up", (100, 50), (112, 25), (114, 4), (100, 110), (102, 160), (100, 210))
    return [st(0), sq(1), st(2), sq(3), st(4), up(5), st(6), sq(7)]


def evaluate_sequence(seq: list[SkeletonFrame]) -> tuple[float, int]:
    hits = 0
    reps = 0
    in_squat = False
    for fr in seq:
        matched_q, _ = match_pose_to_query(fr)
        if matched_q == LABEL_TO_QUERY[fr.gt_label]:
            hits += 1
        if matched_q == LABEL_TO_QUERY["squat"]:
            in_squat = True
        elif matched_q == LABEL_TO_QUERY["standing"] and in_squat:
            reps += 1
            in_squat = False
    return round(hits / len(seq), 4), reps


def main() -> int:
    clean_seq = build_sequence()
    noisy_seq = add_keypoint_jitter(clean_seq, jitter_px=3.0, seed=42)

    clean_acc, clean_reps = evaluate_sequence(clean_seq)
    noisy_acc, noisy_reps = evaluate_sequence(noisy_seq)
    gap = round(abs(clean_acc - noisy_acc), 4)

    report = {
        "frames": len(clean_seq),
        "clean_vlm_pose_acc": clean_acc,
        "noisy_3px_acc": noisy_acc,
        "robustness_gap": gap,
        "completed_squat_reps": clean_reps,
        "noisy_squat_reps": noisy_reps,
    }
    print("Level 3 VLM + Pose Capstone Report:")
    print(json.dumps(report, indent=2))

    assert clean_acc == 1.0 and clean_reps == 2
    assert noisy_acc >= 0.875 and gap <= 0.125
    print("Starter Level 3 VLM & pose checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
