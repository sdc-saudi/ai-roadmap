"""Proof-of-Build Checkpoint tests for Station Zero / Module 03 (Git, Merge Conflicts & Security)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any


def test_feature_branch_workflow_in_isolated_temp_repo(git_demo_mod: Any, tmp_path: Path) -> None:
    repo = tmp_path / "feature-repo"
    repo.mkdir()
    res = git_demo_mod.run_feature_branch_merge_demo(repo)

    assert "main" in res["branches"]
    assert "feat/add-eval-script" in res["branches"]
    assert res["eval_exists"] is True
    assert res["working_tree_clean"] is True
    assert "merge: integrate eval script" in res["graph"]


def test_deterministic_merge_conflict_detection_and_resolution(git_demo_mod: Any, tmp_path: Path) -> None:
    repo_theirs = tmp_path / "conflict-theirs"
    repo_theirs.mkdir()
    report = git_demo_mod.run_merge_conflict_resolution_lab(repo_theirs, strategy="theirs")

    assert report.conflicted_files == ("model_config.yaml",)
    assert len(report.detected_blocks) == 1
    blk = report.detected_blocks[0]
    assert "threshold: 0.78" in blk.ours_content
    assert "threshold: 0.82" in blk.theirs_content
    assert git_demo_mod.has_conflict_markers(report.resolved_content) is False
    assert "threshold: 0.82" in report.resolved_content
    assert report.working_tree_clean is True

    repo_custom = tmp_path / "conflict-custom"
    repo_custom.mkdir()
    custom_report = git_demo_mod.run_merge_conflict_resolution_lab(
        repo_custom,
        custom_resolution="threshold: 0.80",
    )
    assert "threshold: 0.80" in custom_report.resolved_content
    assert git_demo_mod.has_conflict_markers(custom_report.resolved_content) is False
    assert custom_report.working_tree_clean is True


def test_conflict_marker_parser_and_strategies(git_demo_mod: Any) -> None:
    sample_conflict = (
        "header: true\n"
        "<<<<<<< HEAD\n"
        "retries: 2\n"
        "=======\n"
        "retries: 5\n"
        ">>>>>>> feat/resilience\n"
        "footer: true\n"
    )
    assert git_demo_mod.has_conflict_markers(sample_conflict) is True
    blocks = git_demo_mod.parse_conflict_blocks(sample_conflict)
    assert len(blocks) == 1
    assert blocks[0].ours_label == "HEAD"
    assert blocks[0].theirs_label == "feat/resilience"

    ours_out = git_demo_mod.resolve_conflict_text(sample_conflict, strategy="ours")
    assert "retries: 2" in ours_out and "retries: 5" not in ours_out
    assert git_demo_mod.has_conflict_markers(ours_out) is False

    both_out = git_demo_mod.resolve_conflict_text(sample_conflict, strategy="both")
    assert "retries: 2" in both_out and "retries: 5" in both_out
    assert git_demo_mod.has_conflict_markers(both_out) is False


def test_ml_project_gitignore_coverage_with_real_git_check_ignore(
    git_demo_mod: Any, examples_dir: Path
) -> None:
    audit = git_demo_mod.audit_gitignore_coverage(examples_dir / "ml-project.gitignore")
    assert audit.ok is True
    assert audit.missing_expected_ignores == ()
    assert audit.unexpectedly_ignored_safe_files == ()
    assert ".env" in audit.ignored_paths
    assert "weights/model.safetensors" in audit.ignored_paths
    assert "weights/quantized.gguf" in audit.ignored_paths
    assert ".env.example" in audit.unignored_paths
    assert "sample_orders.csv" in audit.unignored_paths


def test_git_workflow_demo_cli_executes_cleanly(examples_dir: Path) -> None:
    script = examples_dir / "git_workflow_demo.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "Deterministic Merge Conflict" in proc.stdout
    assert "All Module 03 Git workflow" in proc.stdout
