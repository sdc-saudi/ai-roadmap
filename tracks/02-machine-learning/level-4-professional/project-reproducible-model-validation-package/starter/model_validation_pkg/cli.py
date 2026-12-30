#!/usr/bin/env python3
"""Deterministic CI CLI entrypoint (`sdc-validate-model`) for the L4 Model Validation Package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model_validation_pkg.gates import (
        ValidationPolicyConfig,
        run_validation_pipeline,
        verify_report_signature,
    )
else:
    from .gates import (
        ValidationPolicyConfig,
        run_validation_pipeline,
        verify_report_signature,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdc-validate-model",
        description="Run reproducible ML validation gates (SHA-256, Polars, ONNX, ECE, Fairlearn, PSI/KS) and emit a signed JSON report.",
    )
    parser.add_argument(
        "--scenario",
        choices=["clean", "tampered-tail", "onnx-skew", "fairness-violation", "drift-breach"],
        default="clean",
        help="Validation scenario to execute (default: clean).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--signing-key",
        type=str,
        default="sdc-t02-l4-ci-signing-key-v1",
        help="HMAC-SHA256 signing key for the JSON report.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path to persist the signed JSON validation report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full signed Pydantic v2 JSON validation report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policy = ValidationPolicyConfig(seed=args.seed, signing_key=args.signing_key)
    report = run_validation_pipeline(scenario=args.scenario, policy=policy)
    sig_ok = verify_report_signature(report, signing_key=args.signing_key)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    p = report.payload
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(
            f"[{p.decision}] scenario={p.scenario} | model={p.model_name} | "
            f"sha256={p.integrity_gate.actual_sha256[:12]}... | "
            f"onnx_skew={p.onnx_parity_gate.max_abs_diff:.2e} | "
            f"ece={p.calibration_gate.ece:.4f} | brier={p.calibration_gate.brier_score:.4f} | "
            f"eod={p.fairness_gate.eod:.4f} | max_psi={p.drift_gate.max_psi:.4f} | "
            f"sig_verified={sig_ok}"
        )
        if p.failing_gates:
            print("Failing gates:", ", ".join(p.failing_gates))
            for reason in p.all_failures:
                print(f"  - {reason}")

    return 0 if (p.exit_code == 0 and sig_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
