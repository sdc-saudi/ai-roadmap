#!/usr/bin/env python3
"""Module 03 Example: Safe, isolated Git branching and merging demonstration."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def run_git(repo_dir: Path, *args: str) -> str:
    """Execute a git command inside repo_dir with isolated local identity."""
    cmd = [
        "git",
        "-C",
        str(repo_dir),
        "-c",
        "user.name=SDC Learner",
        "-c",
        "user.email=learner@sdc.local",
        *args,
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc-git-demo-") as tmp:
        repo = Path(tmp)
        print(f"Isolated temp repository: {repo}")

        run_git(repo, "init", "-b", "main")
        (repo / "README.md").write_text("# Demo AI Project\n", encoding="utf-8")
        run_git(repo, "add", "README.md")
        run_git(repo, "commit", "-m", "chore: initial project README")

        # Create a feature branch instead of editing main directly
        run_git(repo, "switch", "-c", "feat/add-eval-script")
        (repo / "eval.py").write_text("print('Accuracy: 0.92')\n", encoding="utf-8")
        run_git(repo, "add", "eval.py")
        run_git(repo, "commit", "-m", "feat: add initial evaluation script")

        # Switch back and merge feature branch cleanly (--no-ff preserves branch history)
        run_git(repo, "switch", "main")
        run_git(repo, "merge", "--no-ff", "feat/add-eval-script", "-m", "merge: integrate eval script")

        graph = run_git(repo, "log", "--oneline", "--graph", "--decorate")
        print("\nResulting Git Branch Graph:")
        print(graph)

        branches = run_git(repo, "branch", "--list")
        assert "main" in branches and "feat/add-eval-script" in branches
        assert (repo / "eval.py").is_file()
        print("\nAll Git workflow checks passed safely!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
