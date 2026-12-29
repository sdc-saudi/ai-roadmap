#!/usr/bin/env python3
"""CLI entrypoint: train scikit-learn -> ONNX and register @challenger in isolated SQLite MLflow."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from ml_cd_pkg import (
    build_credit_risk_datasets,
    create_isolated_mlflow_client,
    evaluate_and_promote_challenger,
    train_export_and_register_challenger,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ONNX model and register @challenger in SQLite MLflow.")
    parser.add_argument("--store-dir", type=Path, default=None, help="Directory for isolated MLflow SQLite + artifacts.")
    parser.add_argument("--model-name", default="credit-risk-cd")
    parser.add_argument("--git-sha", default="local-dev-sha")
    parser.add_argument("--c-reg", type=float, default=1.0)
    parser.add_argument("--promote", action="store_true", help="Also run golden promotion gate to set @champion.")
    args = parser.parse_args()

    def _run(target_dir: Path) -> dict[str, object]:
        client, tracking_uri, artifacts_dir = create_isolated_mlflow_client(target_dir)
        train_df, golden_df = build_credit_risk_datasets(seed=42)
        prov = train_export_and_register_challenger(
            client,
            artifacts_dir,
            args.model_name,
            train_df,
            golden_df,
            git_sha=args.git_sha,
            c_reg=args.c_reg,
        )
        out: dict[str, object] = {"tracking_uri": tracking_uri, "provenance": prov.model_dump()}
        if args.promote:
            decision = evaluate_and_promote_challenger(client, args.model_name, golden_df)
            out["promotion"] = decision.model_dump()
        return out

    if args.store_dir is not None:
        result = _run(args.store_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t08_p2_train_") as tmp:
            result = _run(Path(tmp))

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
