#!/usr/bin/env python3
"""Train the fairness-invariant credit-risk pipeline, export ONNX + SHA-256 manifest, and verify parity."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from model_api_pkg.training import train_and_export_onnx  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export verified ONNX model artifact.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target directory for credit_risk_model.onnx and manifest.json (uses a temp dir if omitted).",
    )
    parser.add_argument("--model-version", default="credit-risk-onnx-v1.0.0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="sdc_t08_p1_export_") as tmp:
            _, manifest_path, manifest, parity = train_and_export_onnx(
                Path(tmp) / "artifacts",
                model_version=args.model_version,
                seed=args.seed,
            )
            print(f"Exported (ephemeral): {manifest_path.name} | version={manifest.model_version}")
            print(f"SHA-256             : {manifest.sha256[:16]}... | eval_acc={manifest.eval_accuracy}")
            print(
                f"Sklearn/ORT parity  : allclose={parity.allclose} "
                f"(max_diff={parity.max_abs_diff:.2e}, agree={parity.label_agreement:.1%})"
            )
        return 0

    _, manifest_path, manifest, parity = train_and_export_onnx(
        args.output_dir,
        model_version=args.model_version,
        seed=args.seed,
    )
    print(f"Exported artifact   : {manifest_path} | version={manifest.model_version}")
    print(f"SHA-256             : {manifest.sha256[:16]}... | eval_acc={manifest.eval_accuracy}")
    print(
        f"Sklearn/ORT parity  : allclose={parity.allclose} "
        f"(max_diff={parity.max_abs_diff:.2e}, agree={parity.label_agreement:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
