#!/usr/bin/env python3
"""Station 12 Example: Pose estimation and action recognition."""

from __future__ import annotations

import math
from dataclasses import dataclass

Point2D = tuple[float, float]


@dataclass(frozen=True)
class PoseFrame:
    frame_idx: int
    shoulder: Point2D
    elbow: Point2D
    wrist: Point2D
    hip: Point2D
    knee: Point2D
    ankle: Point2D


def joint_angle_deg(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Compute interior angle ABC (in degrees) at vertex joint b."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 < 1e-9 or mag2 < 1e-9:
        return 0.0
    cos_theta = (v1[0] * v2[0] + v1[1] * v2[1]) / (mag1 * mag2)
    cos_clamped = max(-1.0, min(1.0, cos_theta))
    return round(math.degrees(math.acos(cos_clamped)), 2)


def classify_pose_action(frame: PoseFrame) -> tuple[str, dict[str, float]]:
    """Classify body pose from hip-knee-ankle and shoulder-elbow-wrist joint angles."""
    knee_angle = joint_angle_deg(frame.hip, frame.knee, frame.ankle)
    elbow_angle = joint_angle_deg(frame.shoulder, frame.elbow, frame.wrist)
    wrist_above_shoulder = frame.wrist[1] < frame.shoulder[1]  # smaller y = higher in image coords

    if knee_angle < 110.0:
        state = "squat_down"
    elif wrist_above_shoulder and elbow_angle > 140.0:
        state = "arms_raised"
    else:
        state = "standing"
    return state, {"knee_angle": knee_angle, "elbow_angle": elbow_angle}


def count_squat_reps(sequence: list[PoseFrame]) -> tuple[int, list[str]]:
    """Temporal state machine counting complete standing -> squat_down -> standing repetitions."""
    states: list[str] = []
    reps = 0
    in_squat = False
    for fr in sequence:
        st, _ = classify_pose_action(fr)
        states.append(st)
        if st == "squat_down":
            in_squat = True
        elif st == "standing" and in_squat:
            reps += 1
            in_squat = False
    return reps, states


def main() -> int:
    # Image coordinates (origin top-left, y grows downward)
    sample_sequence = [
        PoseFrame(0, (100, 50), (120, 80), (125, 110), (100, 110), (102, 160), (100, 210)),  # standing
        PoseFrame(1, (100, 90), (120, 120), (130, 145), (100, 150), (135, 165), (100, 210)), # squat 1
        PoseFrame(2, (100, 50), (120, 80), (125, 110), (100, 110), (102, 160), (100, 210)),  # standing (rep 1!)
        PoseFrame(3, (100, 92), (120, 122), (130, 147), (100, 152), (136, 166), (100, 210)), # squat 2
        PoseFrame(4, (100, 50), (120, 80), (125, 110), (100, 110), (102, 160), (100, 210)),  # standing (rep 2!)
        PoseFrame(5, (100, 50), (110, 25), (112, 5), (100, 110), (102, 160), (100, 210)),    # arms_raised
    ]

    for fr in sample_sequence:
        st, ang = classify_pose_action(fr)
        print(f"Frame {fr.frame_idx}: action={st:<12} | knee={ang['knee_angle']:>6.2f} deg | elbow={ang['elbow_angle']:>6.2f} deg")

    reps, timeline = count_squat_reps(sample_sequence)
    print(f"Detected Squat Reps={reps} | Timeline={timeline}")

    assert reps == 2
    assert timeline == ["standing", "squat_down", "standing", "squat_down", "standing", "arms_raised"]
    assert abs(joint_angle_deg((0, 1), (0, 0), (1, 0)) - 90.0) < 1e-6
    print("Station 12 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
