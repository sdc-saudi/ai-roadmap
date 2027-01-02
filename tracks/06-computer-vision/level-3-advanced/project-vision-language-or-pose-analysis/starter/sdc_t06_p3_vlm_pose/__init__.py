"""Track 06 Level 3 Capstone: Multimodal VLM Grounding, Pose/Action & Robustness Evaluation Package."""

from __future__ import annotations

from sdc_t06_p3_vlm_pose.cli import main, run_capstone_evaluation
from sdc_t06_p3_vlm_pose.schemas import CapstoneConfig, CapstoneReport

__all__ = ["CapstoneConfig", "CapstoneReport", "main", "run_capstone_evaluation"]
