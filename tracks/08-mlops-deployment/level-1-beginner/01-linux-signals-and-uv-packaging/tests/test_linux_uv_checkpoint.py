"""Deterministic Proof-of-Build checkpoint tests for Track 08 / Station 01."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from packaging.version import Version


def test_disk_usage_reports_real_os_metrics(sdc_t08_s01_mod: Any, tmp_path: Path) -> None:
    report = sdc_t08_s01_mod.inspect_disk_usage(tmp_path, min_free_gb=0.0, max_used_pct=100.0)
    assert report.total_gb > 0
    assert 0.0 <= report.used_pct <= 100.0
    assert report.healthy is True

    unhealthy = sdc_t08_s01_mod.inspect_disk_usage(tmp_path, min_free_gb=1e9, max_used_pct=100.0)
    assert unhealthy.healthy is False


def test_env_audit_masks_secrets_and_detects_missing_keys(sdc_t08_s01_mod: Any) -> None:
    env = {
        "MODEL_ENV": "production",
        "PORT": "8000",
        "OPENAI_API_KEY": "sk-secret-value-123",
        "DB_PASSWORD": "super-secret-password",
        "AUTH_TOKEN": "tok-xyz-789",
    }
    report = sdc_t08_s01_mod.inspect_env_safely(env, required_keys=["MODEL_ENV", "PORT", "MODEL_PATH"])
    assert report.ok is False
    assert report.missing_keys == ["MODEL_PATH"]
    assert report.sanitized_env["OPENAI_API_KEY"] == "***REDACTED***"
    assert report.sanitized_env["DB_PASSWORD"] == "***REDACTED***"
    assert report.sanitized_env["AUTH_TOKEN"] == "***REDACTED***"
    assert report.sanitized_env["MODEL_ENV"] == "production"
    assert set(report.redacted_keys) == {"AUTH_TOKEN", "DB_PASSWORD", "OPENAI_API_KEY"}


def test_ephemeral_socket_probe_detects_free_and_occupied_ports(sdc_t08_s01_mod: Any) -> None:
    free_port = sdc_t08_s01_mod.allocate_ephemeral_port()
    assert 1024 <= free_port <= 65535

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        occupied_port = int(holder.getsockname()[1])
        assert sdc_t08_s01_mod.is_port_available(occupied_port) is False


def test_subprocess_runner_captures_zero_and_nonzero_exit_codes(sdc_t08_s01_mod: Any, tmp_path: Path) -> None:
    ok_res = sdc_t08_s01_mod.run_preflight_command([sys.executable, "-c", "print('ready')"], cwd=tmp_path)
    assert ok_res.ok is True
    assert ok_res.exit_code == 0
    assert ok_res.stdout.strip() == "ready"

    fail_res = sdc_t08_s01_mod.run_preflight_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(2)"],
        cwd=tmp_path,
    )
    assert fail_res.ok is False
    assert fail_res.exit_code == 2
    assert "boom" in fail_res.stderr


def test_shell_script_safety_audit(sdc_t08_s01_mod: Any) -> None:
    good_script = "#!/usr/bin/env bash\nset -euo pipefail\nuv sync --frozen\n"
    assert sdc_t08_s01_mod.audit_shell_script_safety(good_script) == []

    bad_script = "#!/usr/bin/env bash\npytest tests/ || true\n"
    issues = sdc_t08_s01_mod.audit_shell_script_safety(bad_script)
    assert len(issues) == 2
    assert any("pipefail" in msg for msg in issues)
    assert any("|| true" in msg for msg in issues)


def test_real_posix_sigterm_drains_inflight_and_rejects_new_requests(sdc_t08_s01_mod: Any) -> None:
    controller = sdc_t08_s01_mod.GracefulShutdownController()
    entered_event = threading.Event()
    release_event = threading.Event()
    prev_handler = signal.getsignal(signal.SIGTERM)

    def _in_flight_worker() -> None:
        with controller.track_request():
            entered_event.set()
            release_event.wait(timeout=3.0)

    with controller.install_posix_handlers((signal.SIGTERM,)):
        worker = threading.Thread(target=_in_flight_worker)
        worker.start()
        assert entered_event.wait(timeout=2.0)

        # Deliver a REAL POSIX SIGTERM to the current process
        os.kill(os.getpid(), signal.SIGTERM)

        # New admissions must fail immediately while draining
        with pytest.raises(sdc_t08_s01_mod.ServiceDrainingError), controller.track_request():
            pass

        snap_mid = controller.snapshot()
        assert snap_mid.draining is True
        assert int(signal.SIGTERM) in snap_mid.received_signals
        assert snap_mid.in_flight == 1
        assert snap_mid.rejected_requests == 1

        # Release the in-flight worker and assert clean condition-based drain
        release_event.set()
        assert controller.wait_for_drain(timeout_s=3.0) is True
        worker.join(timeout=2.0)

    # Signal handler must be cleanly restored
    assert signal.getsignal(signal.SIGTERM) == prev_handler
    snap_end = controller.snapshot()
    assert snap_end.in_flight == 0
    assert snap_end.completed_requests == 1


def test_bundled_pyproject_toml_passes_strict_audit(
    sdc_t08_s01_mod: Any, sdc_t08_s01_sample_dir: Path
) -> None:
    report = sdc_t08_s01_mod.validate_pyproject_toml(sdc_t08_s01_sample_dir / "pyproject.toml")
    assert report.ok is True
    assert report.uses_hatchling is True
    assert "dev" in report.dependency_groups
    assert "ci" in report.dependency_groups
    assert "pytorch-cpu" in report.uv_indexes
    assert "pytorch-cu124" in report.uv_indexes
    assert report.issues == []


def test_pyproject_audit_catches_unpinned_dev_leak_and_missing_groups(
    sdc_t08_s01_mod: Any, tmp_path: Path
) -> None:
    bad_toml = tmp_path / "pyproject.toml"
    bad_toml.write_text(
        """
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "broken-svc"
version = "0.1.0"
dependencies = ["fastapi", "pytest>=8.0"]
""",
        encoding="utf-8",
    )
    report = sdc_t08_s01_mod.validate_pyproject_toml(bad_toml)
    assert report.ok is False
    assert any("hatchling" in i for i in report.issues)
    assert any("requires-python" in i for i in report.issues)
    assert any("pytest" in i for i in report.issues)
    assert any("Unpinned" in i for i in report.issues)
    assert any("PEP 735" in i for i in report.issues)
    assert any("tool.uv.index" in i for i in report.issues)


def test_bundled_lock_manifest_passes_sha256_integrity(
    sdc_t08_s01_mod: Any, sdc_t08_s01_sample_dir: Path
) -> None:
    report = sdc_t08_s01_mod.verify_lock_manifest(
        sdc_t08_s01_sample_dir / "uv_lock_manifest.json",
        base_dir=sdc_t08_s01_sample_dir,
    )
    assert report.ok is True
    assert sorted(report.verified_files) == ["pyproject.toml", "service_entry.py"]
    assert report.missing_files == []
    assert report.mismatched_files == []


def test_lock_manifest_detects_tampering_and_missing_files(
    sdc_t08_s01_mod: Any, sdc_t08_s01_sample_dir: Path, tmp_path: Path
) -> None:
    work = tmp_path / "service_copy"
    shutil.copytree(sdc_t08_s01_sample_dir, work)

    # Tamper with service_entry.py
    entry = work / "service_entry.py"
    entry.write_text(entry.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

    # Add a phantom missing entry in manifest
    mpath = work / "uv_lock_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["files"]["missing_weights.onnx"] = "0" * 64
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    report = sdc_t08_s01_mod.verify_lock_manifest(mpath, base_dir=work)
    assert report.ok is False
    assert "missing_weights.onnx" in report.missing_files
    assert any(item.startswith("service_entry.py") for item in report.mismatched_files)


def test_pep440_handles_rc_post_dev_and_epochs_beyond_semver(sdc_t08_s01_mod: Any) -> None:
    # Epoch ordering: 1!2.0.0 > 2026.1.0
    assert Version("1!2.0.0") > Version("2026.1.0")

    epoch_res = sdc_t08_s01_mod.evaluate_pep440_constraint("1!2.0.0", ">=1!2.0,<1!3.0")
    assert epoch_res["satisfied"] is True
    assert epoch_res["epoch"] == 1
    assert epoch_res["strict_semver_compatible"] is False

    post_res = sdc_t08_s01_mod.evaluate_pep440_constraint("1.20.1.post1", ">=1.20.1,<2")
    assert post_res["satisfied"] is True
    assert post_res["is_postrelease"] is True
    assert post_res["strict_semver_compatible"] is False

    rc_excluded = sdc_t08_s01_mod.evaluate_pep440_constraint("2.0.0rc1", ">=1.0,<3.0", prereleases=False)
    rc_included = sdc_t08_s01_mod.evaluate_pep440_constraint("2.0.0rc1", ">=1.0,<3.0", prereleases=True)
    assert rc_excluded["satisfied"] is False
    assert rc_included["satisfied"] is True
    assert rc_included["is_prerelease"] is True
    assert rc_included["strict_semver_compatible"] is False

    dev_res = sdc_t08_s01_mod.evaluate_pep440_constraint("2.1.0.dev0", ">=2.0,<3.0", prereleases=True)
    assert dev_res["satisfied"] is True
    assert dev_res["is_devrelease"] is True
    assert dev_res["strict_semver_compatible"] is False


def test_pep440_constraint_resolution_reports_satisfied_unsatisfied_and_missing(sdc_t08_s01_mod: Any) -> None:
    items = sdc_t08_s01_mod.resolve_package_constraints(
        [
            "fastapi>=0.115,<1",
            "pydantic>=2.9,<3",
            "onnxruntime>=1.20,<2",
        ],
        {
            "fastapi": "0.115.8",
            "pydantic": "1.10.18",
        },
    )
    by_pkg = {item.package: item for item in items}
    assert by_pkg["fastapi"].satisfied is True
    assert by_pkg["pydantic"].satisfied is False
    assert by_pkg["onnxruntime"].satisfied is False
    assert by_pkg["onnxruntime"].installed_version is None


def test_pep440_rejects_malformed_version_or_specifier(sdc_t08_s01_mod: Any) -> None:
    with pytest.raises(ValueError, match="Invalid PEP 440 version"):
        sdc_t08_s01_mod.evaluate_pep440_constraint("not-a-version!!!", ">=1.0")
    with pytest.raises(ValueError, match="Invalid PEP 440 specifier"):
        sdc_t08_s01_mod.evaluate_pep440_constraint("1.0.0", ">>>1.0")


def test_station01_main_entrypoint_succeeds(sdc_t08_s01_mod: Any) -> None:
    assert sdc_t08_s01_mod.main() == 0
