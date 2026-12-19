"""Proof-of-Build Checkpoint tests for Station Zero / Module 04 (Docs, ADRs & AI Model Cards)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


VALID_README = """# SDC Bilingual Ticket Router

Deterministic Arabic/English support ticket classification service.

## Setup & Installation

Create an isolated Python 3.12 environment using `uv` and install locked dependencies.

## Dependency Pinning & Lockfile

All runtime and evaluation packages are strictly pinned via `pyproject.toml` and `uv.lock` so CI and local hosts match exactly.

## Reproduction Command

Run the evaluation benchmark end-to-end from the repository root:

```bash
uv sync --frozen
uv run python -m pytest -v tests/
```

## Expected Output & Fixed Seed

All train/validation splits fix `random_state=42` (`seed=42`) for deterministic execution.
Expected held-out benchmark result: `Macro-F1 = 0.91`, `p95 latency = 38 ms`.
"""


def test_random_empty_notes_md_fails_audit_zero_wildcard_cheat(repro_mod: Any, tmp_path: Path) -> None:
    """Regression test for the legacy `any(project_dir.glob('*.md'))` bug."""
    (tmp_path / "notes.md").write_text("", encoding="utf-8")

    result = repro_mod.audit_project(tmp_path)
    assert result.passed is False
    assert result.score == 0
    assert result.readme_ok is False
    assert result.adr_ok is False
    assert result.model_card_ok is False


def test_readme_missing_reproducibility_sections_fails(repro_mod: Any) -> None:
    shallow_readme = (
        "# Toy Project\n\n"
        "## Setup\n"
        "Install dependencies with uv sync and activate the local environment cleanly.\n\n"
        "## Usage\n"
        "Just run the script to see output without specifying commands or seeds.\n"
    )
    res = repro_mod.validate_readme_reproducibility(shallow_readme)
    assert res.ok is False
    assert "pinning" in res.missing_sections
    assert "reproduction_command" in res.missing_sections
    assert "expected_output_and_seed" in res.missing_sections

    full_res = repro_mod.validate_readme_reproducibility(VALID_README)
    assert full_res.ok is True
    assert full_res.missing_sections == ()


def test_bundled_adr_passes_and_incomplete_adr_fails(repro_mod: Any, examples_dir: Path) -> None:
    sample_adr = (examples_dir / "sample_design_note.md").read_text(encoding="utf-8")
    ok_res = repro_mod.validate_adr(sample_adr)
    assert ok_res.ok is True
    assert ok_res.missing_sections == ()

    weak_adr = (
        "# Design Note 002\n"
        "- Status: Draft\n"
        "## Context\nWe want a faster pipeline for ticket routing across Arabic teams.\n"
        "## Options Considered\n1. Only one option listed here.\n"
    )
    bad_res = repro_mod.validate_adr(weak_adr)
    assert bad_res.ok is False
    assert "metadata" in bad_res.missing_sections
    assert "options_considered" in bad_res.missing_sections
    assert "decision" in bad_res.missing_sections


def test_bundled_model_card_passes_and_missing_governance_fails(repro_mod: Any, examples_dir: Path) -> None:
    sample_mc = (examples_dir / "sample_model_card.md").read_text(encoding="utf-8")
    ok_res = repro_mod.validate_model_card(sample_mc)
    assert ok_res.ok is True
    assert ok_res.missing_sections == ()

    incomplete_mc = (
        "# Model Card\n"
        "## Versioning\nVersion 1.0.0 released on 2026-12-19 by the engineering team.\n"
        "## Intended Use\nClassifies short support tickets in Arabic and English queues.\n"
        "## Quantitative Metrics\nThe model performs very well on our internal test cases!\n"
    )
    bad_res = repro_mod.validate_model_card(incomplete_mc)
    assert bad_res.ok is False
    assert "quantitative_metrics" in bad_res.missing_sections
    assert "safety_pdpl_and_bias" in bad_res.missing_sections
    assert "out_of_scope_and_limitations" in bad_res.missing_sections
    assert "data_provenance" in bad_res.missing_sections


def test_complete_project_with_readme_adr_and_model_card_scores_100(
    repro_mod: Any, examples_dir: Path, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text(VALID_README, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".venv/\n.env\n", encoding="utf-8")
    shutil.copy2(examples_dir / "sample_design_note.md", tmp_path / "DESIGN_NOTE.md")
    shutil.copy2(examples_dir / "sample_model_card.md", tmp_path / "MODEL_CARD.md")

    result = repro_mod.audit_project(tmp_path)
    assert result.passed is True
    assert result.score == 100
    assert result.readme_ok is True
    assert result.adr_ok is True
    assert result.model_card_ok is True
    assert result.failures == ()


def test_zero_literal_seed_calque_and_cli_self_check(module_dir: Path, examples_dir: Path) -> None:
    banned_calque = "البذور العشوائية"
    for path in sorted(module_dir.rglob("*")):
        if path.is_file() and path.suffix in {".md", ".py"} and "tests" not in path.parts:
            content = path.read_text(encoding="utf-8")
            assert banned_calque not in content, f"Banned literal calque found in {path.name}"

    proc = subprocess.run(
        [sys.executable, str(examples_dir / "reproducibility_check.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "sample_design_note.md : PASS" in proc.stdout
    assert "sample_model_card.md  : PASS" in proc.stdout
