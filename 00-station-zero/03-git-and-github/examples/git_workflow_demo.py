#!/usr/bin/env python3
"""Module 03 Engineering Lab: Isolated Git branching, deterministic merge conflict resolution, and .gitignore audit.

All Git operations execute inside a caller-provided temporary directory or `tempfile.TemporaryDirectory()`
with local user identity and GPG signing disabled — NEVER mutating the real workspace repository.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CONFLICT_MARKERS: tuple[str, str, str] = ("<<<<<<<", "=======", ">>>>>>>")
CONFLICT_BLOCK_RE = re.compile(
    r"^<{7}\s*(?P<ours_label>[^\n]*)\n"
    r"(?P<ours>.*?)"
    r"^={7}\n"
    r"(?P<theirs>.*?)"
    r"^>{7}\s*(?P<theirs_label>[^\n]*)\n?",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class ConflictBlock:
    """Parsed Git conflict hunk between current branch (ours) and incoming branch (theirs)."""

    ours_label: str
    theirs_label: str
    ours_content: str
    theirs_content: str


@dataclass(frozen=True, slots=True)
class ConflictLabReport:
    """Structured proof of deterministic merge conflict creation, detection, and clean resolution."""

    conflicted_files: tuple[str, ...]
    detected_blocks: tuple[ConflictBlock, ...]
    resolved_content: str
    working_tree_clean: bool
    graph_log: str


@dataclass(frozen=True, slots=True)
class GitignoreAuditResult:
    """Real `git check-ignore` verification result against a project `.gitignore` file."""

    ignored_paths: tuple[str, ...]
    unignored_paths: tuple[str, ...]
    missing_expected_ignores: tuple[str, ...]
    unexpectedly_ignored_safe_files: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing_expected_ignores and not self.unexpectedly_ignored_safe_files


def run_git(repo_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Execute a git command inside `repo_dir` with isolated identity and GPG signing disabled."""
    cmd = [
        "git",
        "-C",
        str(repo_dir),
        "-c",
        "user.name=SDC Learner",
        "-c",
        "user.email=learner@sdc.local",
        "-c",
        "commit.gpgsign=false",
        *args,
    ]
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def has_conflict_markers(text: str) -> bool:
    """Return True if any standard Git merge conflict marker line is present."""
    return any(line.startswith(CONFLICT_MARKERS) for line in text.splitlines())


def parse_conflict_blocks(text: str) -> list[ConflictBlock]:
    """Extract all structured `<<<<<<< / ======= / >>>>>>>` conflict hunks from a conflicted file."""
    blocks: list[ConflictBlock] = []
    for match in CONFLICT_BLOCK_RE.finditer(text):
        blocks.append(
            ConflictBlock(
                ours_label=match.group("ours_label").strip(),
                theirs_label=match.group("theirs_label").strip(),
                ours_content=match.group("ours"),
                theirs_content=match.group("theirs"),
            )
        )
    return blocks


def resolve_conflict_text(
    text: str,
    *,
    strategy: Literal["ours", "theirs", "both"] = "theirs",
    custom_resolution: str | None = None,
) -> str:
    """Programmatically resolve Git conflict markers and verify zero markers remain."""
    if not has_conflict_markers(text):
        return text

    def _replace(match: re.Match[str]) -> str:
        if custom_resolution is not None:
            return custom_resolution if custom_resolution.endswith("\n") else f"{custom_resolution}\n"
        if strategy == "ours":
            return match.group("ours")
        if strategy == "theirs":
            return match.group("theirs")
        if strategy == "both":
            return match.group("ours") + match.group("theirs")
        raise ValueError(f"Unsupported conflict resolution strategy: {strategy!r}")

    resolved = CONFLICT_BLOCK_RE.sub(_replace, text)
    if has_conflict_markers(resolved):
        raise ValueError("Unresolved Git conflict markers remain after programmatic resolution")
    return resolved


def run_feature_branch_merge_demo(repo_dir: Path) -> dict[str, object]:
    """Run a clean Feature Branch (`--no-ff`) workflow inside `repo_dir`."""
    run_git(repo_dir, "init", "-b", "main")
    (repo_dir / "README.md").write_text("# Demo AI Project\n", encoding="utf-8")
    run_git(repo_dir, "add", "README.md")
    run_git(repo_dir, "commit", "-m", "chore: initial project README")

    run_git(repo_dir, "switch", "-c", "feat/add-eval-script")
    (repo_dir / "eval.py").write_text("print('Accuracy: 0.92')\n", encoding="utf-8")
    run_git(repo_dir, "add", "eval.py")
    run_git(repo_dir, "commit", "-m", "feat: add initial evaluation script")

    run_git(repo_dir, "switch", "main")
    run_git(repo_dir, "merge", "--no-ff", "feat/add-eval-script", "-m", "merge: integrate eval script")

    branches = run_git(repo_dir, "branch", "--list").stdout.strip()
    graph = run_git(repo_dir, "log", "--oneline", "--graph", "--decorate").stdout.strip()
    status = run_git(repo_dir, "status", "--porcelain").stdout.strip()
    return {
        "branches": branches,
        "graph": graph,
        "eval_exists": (repo_dir / "eval.py").is_file(),
        "working_tree_clean": status == "",
    }


def run_merge_conflict_resolution_lab(
    repo_dir: Path,
    *,
    strategy: Literal["ours", "theirs", "both"] = "theirs",
    custom_resolution: str | None = None,
) -> ConflictLabReport:
    """Create a deterministic merge conflict, detect markers, resolve cleanly, and commit the merge."""
    run_git(repo_dir, "init", "-b", "main")
    cfg = repo_dir / "model_config.yaml"
    cfg.write_text("model: qwen-2.5-7b\nthreshold: 0.70\nmax_tokens: 512\n", encoding="utf-8")
    run_git(repo_dir, "add", "model_config.yaml")
    run_git(repo_dir, "commit", "-m", "chore: add baseline model_config.yaml")

    # Branch A (feature): raise threshold to 0.82
    run_git(repo_dir, "switch", "-c", "feat/tune-threshold")
    cfg.write_text("model: qwen-2.5-7b\nthreshold: 0.82\nmax_tokens: 512\n", encoding="utf-8")
    run_git(repo_dir, "add", "model_config.yaml")
    run_git(repo_dir, "commit", "-m", "feat: raise confidence threshold to 0.82")

    # Branch B (main): concurrently modify exact same line to 0.78
    run_git(repo_dir, "switch", "main")
    cfg.write_text("model: qwen-2.5-7b\nthreshold: 0.78\nmax_tokens: 512\n", encoding="utf-8")
    run_git(repo_dir, "add", "model_config.yaml")
    run_git(repo_dir, "commit", "-m", "fix: calibrate main threshold to 0.78")

    # Trigger deterministic merge conflict
    merge_proc = run_git(repo_dir, "merge", "feat/tune-threshold", check=False)
    if merge_proc.returncode == 0:
        raise RuntimeError("Expected deterministic merge conflict, but merge succeeded without conflict")

    unmerged_raw = run_git(repo_dir, "diff", "--name-only", "--diff-filter=U").stdout.strip()
    conflicted_files = tuple(line.strip() for line in unmerged_raw.splitlines() if line.strip())
    conflicted_text = cfg.read_text(encoding="utf-8")
    if not has_conflict_markers(conflicted_text):
        raise RuntimeError("Conflict markers were not found in model_config.yaml after failed merge")

    blocks = tuple(parse_conflict_blocks(conflicted_text))
    if not blocks:
        raise RuntimeError("Failed to parse structured conflict blocks from conflicted file")

    resolved_text = resolve_conflict_text(
        conflicted_text,
        strategy=strategy,
        custom_resolution=custom_resolution,
    )
    cfg.write_text(resolved_text, encoding="utf-8")
    run_git(repo_dir, "add", "model_config.yaml")
    run_git(repo_dir, "commit", "-m", "merge: resolve threshold conflict in model_config.yaml")

    clean_status = run_git(repo_dir, "status", "--porcelain").stdout.strip() == ""
    graph = run_git(repo_dir, "log", "--oneline", "--graph", "--decorate").stdout.strip()
    return ConflictLabReport(
        conflicted_files=conflicted_files,
        detected_blocks=blocks,
        resolved_content=resolved_text,
        working_tree_clean=clean_status,
        graph_log=graph,
    )


def audit_gitignore_coverage(
    gitignore_path: Path,
    *,
    must_ignore: tuple[str, ...] = (
        ".env",
        ".env.production",
        ".venv/bin/python",
        "secrets/prod.pem",
        "weights/model.safetensors",
        "weights/quantized.gguf",
        "checkpoints/best.pt",
        "data/raw/customers.csv",
        "__pycache__/app.cpython-312.pyc",
    ),
    must_allow: tuple[str, ...] = (
        ".env.example",
        "sample_orders.csv",
        "README.md",
    ),
) -> GitignoreAuditResult:
    """Verify `.gitignore` rules using Git's actual `git check-ignore` engine inside a temp repo."""
    with tempfile.TemporaryDirectory(prefix="sdc-gitignore-audit-") as tmp:
        repo = Path(tmp)
        run_git(repo, "init", "-b", "main")
        shutil.copy2(gitignore_path, repo / ".gitignore")

        ignored: list[str] = []
        unignored: list[str] = []
        for rel in (*must_ignore, *must_allow):
            proc = run_git(repo, "check-ignore", "--no-index", rel, check=False)
            if proc.returncode == 0:
                ignored.append(rel)
            else:
                unignored.append(rel)

        ignored_set = set(ignored)
        missing_ignores = tuple(p for p in must_ignore if p not in ignored_set)
        blocked_safe = tuple(p for p in must_allow if p in ignored_set)
        return GitignoreAuditResult(
            ignored_paths=tuple(ignored),
            unignored_paths=tuple(unignored),
            missing_expected_ignores=missing_ignores,
            unexpectedly_ignored_safe_files=blocked_safe,
        )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc-git-branch-demo-") as tmp1:
        branch_res = run_feature_branch_merge_demo(Path(tmp1))
        print("=== 1. Clean Feature Branch Merge (--no-ff) ===")
        print(branch_res["graph"])
        assert branch_res["eval_exists"] and branch_res["working_tree_clean"]

    with tempfile.TemporaryDirectory(prefix="sdc-git-conflict-demo-") as tmp2:
        conflict_res = run_merge_conflict_resolution_lab(
            Path(tmp2),
            custom_resolution="threshold: 0.80",
        )
        print("\n=== 2. Deterministic Merge Conflict Detection & Resolution ===")
        print(f"Conflicted files : {conflict_res.conflicted_files}")
        blk = conflict_res.detected_blocks[0]
        print(f"Ours ({blk.ours_label})   : {blk.ours_content.strip()!r}")
        print(f"Theirs ({blk.theirs_label}): {blk.theirs_content.strip()!r}")
        print(f"Resolved cleanly : {conflict_res.working_tree_clean}")
        print(conflict_res.graph_log)
        assert conflict_res.working_tree_clean
        assert not has_conflict_markers(conflict_res.resolved_content)

    gitignore_file = Path(__file__).with_name("ml-project.gitignore")
    gi_audit = audit_gitignore_coverage(gitignore_file)
    print("\n=== 3. Real git check-ignore Audit (ml-project.gitignore) ===")
    print(f"Ignored sensitive/large files : {len(gi_audit.ignored_paths)}")
    print(f"Allowed safe templates        : {gi_audit.unignored_paths}")
    assert gi_audit.ok, f"Gitignore audit failed: {gi_audit}"

    print("\nAll Module 03 Git workflow, conflict-resolution, and gitignore checks passed safely!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
