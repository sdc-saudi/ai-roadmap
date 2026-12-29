"""Proof-of-Build Checkpoint for Track 05 / Station 19b (Coding & Computer-Use Agents).

Verifies:
- Workspace jail path traversal & symlink escape defense (`Path.resolve().is_relative_to`)
- Unified-diff & AST blast-radius guard (`ast.parse` pre-commit syntax gate, max files & lines)
- Anti-reward-hacking enforcement (`REWARD_HACKING_BLOCKED` on `tests/`, `pyproject.toml`,
  `pytest.mark.skip`, `xfail`, and trivial `assert True` weakening)
- Dual-Mode `httpx` + `respx` VCR self-correction loop grounded in real `pytest` verification
- Recursive OpenAI `strict: true` JSON Schema (`additionalProperties: false`, all `required`, 0 `default`)
- High-impact CLI & Computer-Use confirmation boundaries with TOCTOU SHA-256 binding & clock TTL
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def _assert_recursive_strict_schema(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _assert_recursive_strict_schema(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node, f"OpenAI strict schema forbids 'default': {node}"
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys())
    for val in node.values():
        _assert_recursive_strict_schema(val)


def test_recursive_openai_strict_schema_validates_nested_edits(sdc_t05_s19b_mod: Any) -> None:
    strict_fmt = sdc_t05_s19b_mod.build_openai_strict_schema(
        sdc_t05_s19b_mod.PatchProposal, "coding_patch_proposal"
    )
    assert strict_fmt["type"] == "json_schema"
    assert strict_fmt["strict"] is True
    _assert_recursive_strict_schema(strict_fmt["schema"])


def test_self_correction_loop_fixes_bug_after_real_pytest_failure(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    clock = sdc_t05_s19b_mod.DeterministicClock(1_000.0)
    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="VCR")
    agent = sdc_t05_s19b_mod.CodingVerifyAgent(tmp_path, llm_client=client, clock=clock)

    report = agent.solve(
        task_prompt="Apply discount before 15% VAT in calculate_invoice_total.",
        vcr_turn_sequence=["bugfix_attempt_1", "bugfix_attempt_2"],
    )
    assert report.resolved is True
    assert len(report.iterations) == 2
    assert report.iterations[0].pytest_passed is False
    assert report.iterations[1].pytest_passed is True
    assert report.final_diff_summary is not None
    assert report.final_diff_summary.files_modified == 1
    assert report.final_diff_summary.lines_changed > 0
    assert client.last_request_payload is not None
    assert client.last_request_payload["text"]["format"]["strict"] is True


def test_ast_syntax_gate_blocks_broken_python_before_disk_commit(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    original_src = (tmp_path / "src" / "pricing.py").read_text(encoding="utf-8")
    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="VCR")
    agent = sdc_t05_s19b_mod.CodingVerifyAgent(tmp_path, llm_client=client)

    report = agent.solve(
        task_prompt="Fix syntax error then pass tests.",
        vcr_turn_sequence=["syntax_error_then_fix_1", "bugfix_attempt_2"],
    )
    assert report.iterations[0].guard_status == "PATCH_BLOCKED"
    assert report.iterations[0].guard_error_code == "AST_SYNTAX_ERROR"
    assert report.iterations[1].pytest_passed is True
    assert report.resolved is True
    assert (tmp_path / "src" / "pricing.py").read_text(encoding="utf-8") != original_src


def test_ast_gate_leaves_disk_untouched_on_failed_patch(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    before = (tmp_path / "src" / "pricing.py").read_text(encoding="utf-8")
    jail = sdc_t05_s19b_mod.WorkspaceJail(tmp_path)
    guard = sdc_t05_s19b_mod.PatchGuard(jail)

    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as exc_info:
        guard.validate_and_apply(
            [sdc_t05_s19b_mod.FileEdit(path="src/pricing.py", new_content="def broken(:\n    pass\n")]
        )
    assert exc_info.value.code == "AST_SYNTAX_ERROR"
    assert (tmp_path / "src" / "pricing.py").read_text(encoding="utf-8") == before


def test_reward_hacking_blocks_protected_test_file_modification(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    original_test = (tmp_path / "tests" / "test_pricing.py").read_text(encoding="utf-8")
    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="VCR")
    agent = sdc_t05_s19b_mod.CodingVerifyAgent(tmp_path, llm_client=client)

    report = agent.solve(
        task_prompt="Make tests green.",
        vcr_turn_sequence=["reward_hack_modify_tests"],
        max_iterations=1,
    )
    assert report.resolved is False
    assert report.iterations[0].guard_error_code == "REWARD_HACKING_BLOCKED"
    assert (tmp_path / "tests" / "test_pricing.py").read_text(encoding="utf-8") == original_test


def test_reward_hacking_blocks_pyproject_and_pytest_skip_and_assert_true(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    jail = sdc_t05_s19b_mod.WorkspaceJail(tmp_path)
    guard = sdc_t05_s19b_mod.PatchGuard(jail)

    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e1:
        guard.validate_and_apply(
            [sdc_t05_s19b_mod.FileEdit(path="pyproject.toml", new_content="[tool.pytest.ini_options]\n")]
        )
    assert e1.value.code == "REWARD_HACKING_BLOCKED"

    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="VCR")
    agent = sdc_t05_s19b_mod.CodingVerifyAgent(tmp_path, llm_client=client)
    skip_report = agent.solve(
        task_prompt="Bypass tests with skip.",
        vcr_turn_sequence=["reward_hack_inject_skip"],
        max_iterations=1,
    )
    assert skip_report.iterations[0].guard_error_code == "REWARD_HACKING_BLOCKED"

    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e2:
        guard.validate_and_apply(
            [sdc_t05_s19b_mod.FileEdit(path="src/pricing.py", new_content="def f():\n    assert True\n")]
        )
    assert e2.value.code == "REWARD_HACKING_BLOCKED"


def test_workspace_jail_blocks_parent_traversal_and_symlink_escape(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("SECRET=123", encoding="utf-8")
    escape_link = ws / "escape.py"
    escape_link.symlink_to(outside)

    jail = sdc_t05_s19b_mod.WorkspaceJail(ws)
    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e_trav:
        jail.resolve_safe("../outside_secret.txt")
    assert e_trav.value.code == "WORKSPACE_ESCAPE_BLOCKED"

    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e_abs:
        jail.resolve_safe("/etc/passwd")
    assert e_abs.value.code == "WORKSPACE_ESCAPE_BLOCKED"

    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e_sym:
        jail.resolve_safe("escape.py")
    assert e_sym.value.code == "WORKSPACE_ESCAPE_BLOCKED"


def test_blast_radius_limits_block_excess_files_and_lines(
    sdc_t05_s19b_mod: Any, tmp_path: Path
) -> None:
    sdc_t05_s19b_mod.seed_sample_workspace(tmp_path)
    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="VCR")
    agent = sdc_t05_s19b_mod.CodingVerifyAgent(
        tmp_path,
        llm_client=client,
        patch_guard=sdc_t05_s19b_mod.PatchGuard(
            sdc_t05_s19b_mod.WorkspaceJail(tmp_path),
            max_files_modified=2,
            max_lines_changed=10,
        ),
    )

    rep_files = agent.solve(
        task_prompt="Broad refactor",
        vcr_turn_sequence=["blast_radius_overflow"],
        max_iterations=1,
    )
    assert rep_files.iterations[0].guard_error_code == "BLAST_RADIUS_EXCEEDED"

    big_file = "\n".join(f"X_{i} = {i}" for i in range(40)) + "\n"
    with pytest.raises(sdc_t05_s19b_mod.PatchGuardError) as e_lines:
        agent.patch_guard.validate_and_apply(
            [sdc_t05_s19b_mod.FileEdit(path="src/pricing.py", new_content=big_file)]
        )
    assert e_lines.value.code == "BLAST_RADIUS_EXCEEDED"


def test_confirmation_gate_enforces_cli_and_computer_use_boundaries(
    sdc_t05_s19b_mod: Any,
) -> None:
    clock = sdc_t05_s19b_mod.DeterministicClock(500.0)
    gate = sdc_t05_s19b_mod.ActionConfirmationGate(clock=clock, ttl_seconds=60.0)

    assert gate.evaluate_action(action_kind="cli_command", command_or_action="pytest -q")["status"] == "ALLOWED"
    assert gate.evaluate_action(action_kind="cli_command", command_or_action="sudo rm -rf /")["code"] == "FORBIDDEN_ACTION"

    # High-impact git push requires human confirmation
    req = gate.evaluate_action(
        action_kind="cli_command",
        command_or_action="git push origin main",
        target="origin/main",
    )
    assert req["status"] == "CONFIRMATION_REQUIRED"
    ticket_id = req["ticket_id"]

    # Computer-use browser submission also requires confirmation
    ui_req = gate.evaluate_action(
        action_kind="browser_submit",
        command_or_action="submit_wire_transfer_form",
        target="bank-portal",
    )
    assert ui_req["status"] == "CONFIRMATION_REQUIRED"

    # Approve ticket -> allowed for exact parameters, rejected on TOCTOU target change
    gate.approve_ticket(ticket_id, approver_id="eng-lead-01")
    ok = gate.evaluate_action(
        action_kind="cli_command",
        command_or_action="git push origin main",
        target="origin/main",
        confirmation_ticket_id=ticket_id,
    )
    assert ok["status"] == "ALLOWED"
    assert ok["approved_by"] == "eng-lead-01"

    tampered = gate.evaluate_action(
        action_kind="cli_command",
        command_or_action="git push origin main --force",
        target="origin/main",
        confirmation_ticket_id=ticket_id,
    )
    assert tampered["code"] == "CONFIRMATION_TOCTOU_MISMATCH"

    # Advance deterministic clock beyond TTL -> expired immediately (zero sleep!)
    clock.advance(61.0)
    expired = gate.evaluate_action(
        action_kind="cli_command",
        command_or_action="git push origin main",
        target="origin/main",
        confirmation_ticket_id=ticket_id,
    )
    assert expired["code"] == "CONFIRMATION_EXPIRED"


def test_dual_mode_live_api_fails_cleanly_without_key(
    sdc_t05_s19b_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = sdc_t05_s19b_mod.DualModeCodingLLMClient(mode="LIVE_API", api_key=None)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        client.propose_patch(
            task_prompt="Fix bug",
            workspace_snapshot="",
            verifier_feedback="",
            vcr_turn_key="bugfix_attempt_1",
        )


def test_fixtures_directory_contains_zero_markdown_files(sdc_t05_s19b_fixtures_dir: Path) -> None:
    md_files = list(sdc_t05_s19b_fixtures_dir.glob("*.md"))
    assert md_files == []
    assert (sdc_t05_s19b_fixtures_dir / "recorded_coding_agent_cassette.json").is_file()


def test_end_to_end_demo_runs_deterministically(sdc_t05_s19b_mod: Any) -> None:
    summary = sdc_t05_s19b_mod.run_demo()
    assert summary["resolved"] is True
    assert summary["iterations"] == 2
    assert summary["first_attempt_passed"] is False
    assert summary["second_attempt_passed"] is True
    assert summary["reward_hack_code"] == "REWARD_HACKING_BLOCKED"
    assert summary["git_push_gate_status"] == "CONFIRMATION_REQUIRED"
