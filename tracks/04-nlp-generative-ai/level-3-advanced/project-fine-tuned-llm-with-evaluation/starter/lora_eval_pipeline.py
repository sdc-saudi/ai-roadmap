#!/usr/bin/env python3
"""Runnable CLI wrapper for Track 04 Level 3 Capstone (`sdc_t04_p3_llm_eval`)."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from sdc_t04_p3_llm_eval.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
