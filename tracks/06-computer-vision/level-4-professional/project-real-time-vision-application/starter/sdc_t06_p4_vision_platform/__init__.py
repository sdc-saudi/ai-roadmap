"""Track 06 Level 4 Graduation Capstone — Modular Production Computer Vision Platform."""

from __future__ import annotations

from .app import BoundedFrameRingBuffer, create_default_app, create_platform_app
from .cli import PlatformEvalConfig, main, run_platform_release_evaluation
from .schemas import VisionInspectRequest, VisionInspectResponse, VisionPlatformReleaseReport

__all__ = [
    "BoundedFrameRingBuffer",
    "PlatformEvalConfig",
    "VisionInspectRequest",
    "VisionInspectResponse",
    "VisionPlatformReleaseReport",
    "create_default_app",
    "create_platform_app",
    "main",
    "run_platform_release_evaluation",
]
