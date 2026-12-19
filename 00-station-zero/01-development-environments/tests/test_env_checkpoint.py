"""Proof-of-Build Checkpoint tests for Station Zero / Module 01 (Development Environments)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def test_valid_env_matching_example_passes(check_env_mod: Any, examples_dir: Path, tmp_path: Path) -> None:
    example_file = examples_dir / "sample.env.example"
    valid_env = tmp_path / ".env"
    valid_env.write_text(
        'APP_ENV=development\n'
        'LOG_LEVEL="DEBUG"\n'
        'MAX_WORKERS=4\n'
        'OPENAI_API_KEY=\n'
        'HF_TOKEN=\n',
        encoding="utf-8",
    )

    res = check_env_mod.validate_env_file(valid_env, example_file)
    assert res.ok is True
    assert res.missing_keys == ()
    assert res.malformed_lines == ()
    assert res.placeholder_keys == ()
    assert res.secret_leak_keys == ()
    assert "APP_ENV" in res.parsed_keys


def test_missing_required_keys_are_detected(check_env_mod: Any, examples_dir: Path, tmp_path: Path) -> None:
    example_file = examples_dir / "sample.env.example"
    incomplete_env = tmp_path / ".env"
    incomplete_env.write_text("APP_ENV=production\nLOG_LEVEL=\n", encoding="utf-8")

    res = check_env_mod.validate_env_file(incomplete_env, example_file)
    assert res.ok is False
    assert "LOG_LEVEL" in res.missing_keys
    assert "MAX_WORKERS" in res.missing_keys
    assert "OPENAI_API_KEY" in res.missing_keys


def test_malformed_and_unquoted_lines_are_rejected(check_env_mod: Any, tmp_path: Path) -> None:
    bad_env = tmp_path / ".env"
    bad_env.write_text(
        "NO_EQUALS_HERE\n"
        "123BAD_KEY=value\n"
        'UNBALANCED="missing_end\n'
        "APP_NAME=My Unquoted App\n"
        'GOOD_QUOTED="My Quoted App"\n',
        encoding="utf-8",
    )

    res = check_env_mod.validate_env_file(bad_env)
    assert res.ok is False
    assert len(res.malformed_lines) == 4
    assert res.parsed_keys == ("GOOD_QUOTED",)


def test_placeholder_and_secret_leak_detection(check_env_mod: Any, tmp_path: Path) -> None:
    placeholder_env = tmp_path / ".env.placeholder"
    placeholder_env.write_text(
        "APP_ENV=development\n"
        "OPENAI_API_KEY=YOUR_API_KEY\n"
        "HF_TOKEN=<your-hf-token>\n",
        encoding="utf-8",
    )
    ph_res = check_env_mod.validate_env_file(placeholder_env)
    assert ph_res.ok is False
    assert set(ph_res.placeholder_keys) == {"OPENAI_API_KEY", "HF_TOKEN"}

    leaked_env = tmp_path / ".env.leaked"
    leaked_env.write_text(
        "APP_ENV=production\n"
        "OPENAI_API_KEY=sk-proj-AbCdEfGhIjKlMnOpQrStUvWx123456\n"
        "GITHUB_TOKEN=ghp_1234567890abcdefghij1234567890abcd\n"
        "HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz123456\n",
        encoding="utf-8",
    )
    leak_res = check_env_mod.validate_env_file(leaked_env, allow_live_secrets=False)
    assert leak_res.ok is False
    assert set(leak_res.secret_leak_keys) == {"OPENAI_API_KEY", "GITHUB_TOKEN", "HF_TOKEN"}

    local_res = check_env_mod.validate_env_file(leaked_env, allow_live_secrets=True)
    assert local_res.ok is True
    assert local_res.secret_leak_keys == ()


def test_bundled_sample_env_example_and_cli_execution(examples_dir: Path) -> None:
    script = examples_dir / "check_env.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["python_supported"] is True
    assert "uv" in payload["cli_tools"]
    assert payload["env_validation"]["ok"] is True
    assert payload["env_validation"]["secret_leak_keys"] == []


def test_setup_project_sh_uses_uv_and_passes_bash_syntax_check(examples_dir: Path) -> None:
    setup_sh = examples_dir / "setup_project.sh"
    text = setup_sh.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "uv venv" in text
    assert "uv lock" in text
    assert "uv sync" in text
    assert "pyproject.toml" in text
    assert "uv.lock" in text

    syntax_proc = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
    assert syntax_proc.returncode == 0, syntax_proc.stderr
