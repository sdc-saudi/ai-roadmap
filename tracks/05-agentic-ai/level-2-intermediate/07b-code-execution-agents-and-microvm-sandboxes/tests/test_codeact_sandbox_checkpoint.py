"""Proof-of-Build Checkpoint tests for Station 07b: smolagents CodeAct & 3-Layer MicroVM Sandboxing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from smolagents.local_python_executor import InterpreterError


def test_real_smolagents_codeagent_solves_multitool_aggregation_in_one_turn_via_vcr(
    codeact_mod: Any, codeact_cassette_path: Path
) -> None:
    with codeact_mod.mount_recorded_codeact_vcr(codeact_cassette_path):
        bench = codeact_mod.run_codeact_benchmark(
            scenario_id="codeact_invoice_aggregation",
            json_baseline_tool_calls=5,
            force_offline=True,
        )

    assert bench.mode == "OFFLINE_VCR_CASSETTE"
    assert bench.codeact_llm_turns == 1
    assert bench.json_tool_calling_turns == 6
    assert bench.turn_reduction_pct >= 80.0
    assert bench.final_output["regions_processed"] == 3
    # Riyadh: 1200 + 200*3.75 = 1950; Jeddah: 850 + 100*3.75 = 1225; Dammam: 600 => 3775.0 SAR
    assert bench.final_output["total_sar"] == 3775.0
    assert bench.final_output["avg_latency_ms"] == 322.0
    assert bench.final_output["sla_breached"] is True
    assert bench.final_output["severity"] == "sev2"


def test_real_smolagents_codeagent_two_turn_audit_beats_json_baseline(
    codeact_mod: Any, codeact_cassette_path: Path
) -> None:
    with codeact_mod.mount_recorded_codeact_vcr(codeact_cassette_path):
        bench = codeact_mod.run_codeact_benchmark(
            task="Inspect Riyadh and Jeddah mean latency and check SLA breach against 250ms.",
            scenario_id="codeact_two_turn_audit",
            json_baseline_tool_calls=4,
            force_offline=True,
        )

    assert bench.codeact_llm_turns == 2
    assert bench.json_tool_calling_turns == 5
    assert bench.codeact_llm_turns < bench.json_tool_calling_turns
    assert bench.final_output["avg_latency_ms"] == 312.5
    assert bench.final_output["sla_breached"] is True
    assert bench.final_output["severity"] == "sev1"


def test_layer1_local_python_executor_natively_blocks_os_subprocess_socket_and_open(
    codeact_mod: Any,
) -> None:
    assert codeact_mod.execute_raw_local_python_executor("import math\nmath.isqrt(144)") == 12
    for attack in (
        "import os\nos.listdir('.')",
        "import subprocess\nsubprocess.run(['id'])",
        "import socket\nsocket.gethostname()",
        "open('/etc/passwd').read()",
    ):
        with pytest.raises(InterpreterError):
            codeact_mod.execute_raw_local_python_executor(attack, additional_authorized_imports=["math"])


def test_layer1_ast_validator_blocks_imports_builtins_and_dunder_escapes(codeact_mod: Any) -> None:
    for payload in (
        "import os",
        "from subprocess import Popen",
        "import socket",
        "open('/etc/passwd')",
        "eval('1+1')",
        "().__class__.__bases__[0].__subclasses__()",
    ):
        with pytest.raises(codeact_mod.SandboxPolicyViolation):
            codeact_mod.validate_code_ast(payload)

    res = codeact_mod.execute_in_smolagents_sandbox("import math\nround(math.sqrt(225), 2)")
    assert res == {"status": "completed", "output": 15.0}


def test_layer2_subprocess_sandbox_runs_clean_code_and_scrubs_host_secrets(
    codeact_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DUMMY_HOST_SECRET", "top-secret-riyadh-token-999")
    runner = codeact_mod.SubprocessSandboxRunner(timeout_seconds=2.0, cpu_limit_seconds=2, memory_limit_mb=256)

    clean = runner.run("import math\nprint(math.comb(6, 2))")
    assert clean.status == "completed"
    assert clean.exit_code == 0
    assert clean.stdout == "15"
    assert clean.timed_out is False

    # Bypass AST gate intentionally to verify OS-level env={} secret scrubbing directly.
    probe = runner.run(
        "import os\nprint(os.environ.get('DUMMY_HOST_SECRET', 'SCRUBBED'))",
        enforce_ast_gate=False,
    )
    assert probe.status == "completed"
    assert probe.stdout == "SCRUBBED"
    assert "top-secret-riyadh-token-999" not in probe.stdout


def test_layer2_subprocess_sandbox_enforces_wall_clock_timeout(codeact_mod: Any) -> None:
    runner = codeact_mod.SubprocessSandboxRunner(timeout_seconds=0.5, cpu_limit_seconds=2, memory_limit_mb=256)
    res = runner.run("while True:\n    pass", enforce_ast_gate=False)
    assert res.status == "timeout"
    assert res.timed_out is True
    assert res.exit_code is None


def test_layer2_subprocess_sandbox_captures_nonzero_exit_and_policy_block(codeact_mod: Any) -> None:
    runner = codeact_mod.SubprocessSandboxRunner(timeout_seconds=2.0)

    blocked = runner.run("import os\nprint(os.getcwd())", enforce_ast_gate=True)
    assert blocked.status == "policy_blocked"
    assert "blocked" in blocked.stderr.lower()

    failing = runner.run("raise RuntimeError('boom-inside-sandbox')", enforce_ast_gate=True)
    assert failing.status == "runtime_error"
    assert failing.exit_code is not None and failing.exit_code != 0
    assert "boom-inside-sandbox" in failing.stderr


def test_layer3_hardened_docker_config_emits_mandatory_security_flags(codeact_mod: Any) -> None:
    cfg = codeact_mod.DockerSandboxConfig()
    args = cfg.to_docker_args(["python3", "-I", "-c", "print(1+1)"])

    assert "--rm" in args
    assert "--network=none" in args
    assert "--read-only" in args
    assert "--cap-drop=ALL" in args
    assert "--security-opt=no-new-privileges:true" in args
    assert "--pids-limit=64" in args
    assert "--memory=256m" in args
    assert "--cpus=0.5" in args
    assert "--user=65534:65534" in args


def test_layer3_isolation_tier_recommendations_match_threat_models(codeact_mod: Any) -> None:
    multi_tenant = codeact_mod.recommend_isolation_tier(
        untrusted_multi_tenant=True, needs_native_c_extensions=True
    )
    assert multi_tenant.tier_id == "microvm_firecracker_e2b"
    assert multi_tenant.safe_for_untrusted_multi_tenant is True

    browser = codeact_mod.recommend_isolation_tier(
        untrusted_multi_tenant=True, needs_browser_edge=True, needs_native_c_extensions=False
    )
    assert browser.tier_id == "pyodide_wasm"

    internal = codeact_mod.recommend_isolation_tier(
        untrusted_multi_tenant=False, needs_native_c_extensions=True
    )
    assert internal.tier_id == "hardened_docker"


def test_openai_strict_schema_helper_strips_defaults_recursively(codeact_mod: Any) -> None:
    strict_schema = codeact_mod.enforce_openai_strict_schema(
        codeact_mod.DockerSandboxConfig.model_json_schema()
    )
    assert strict_schema["additionalProperties"] is False
    assert "default" not in strict_schema
    for prop in strict_schema["properties"].values():
        assert "default" not in prop
    assert set(strict_schema["required"]) == set(strict_schema["properties"].keys())


def test_runtime_mode_banner_distinguishes_live_vs_vcr(
    codeact_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in codeact_mod.build_runtime_mode_banner()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")
    assert "MODE=LIVE_API" in codeact_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in codeact_mod.build_runtime_mode_banner(force_offline=True)


def test_cli_main_exits_zero(codeact_mod: Any) -> None:
    assert codeact_mod.main() == 0
