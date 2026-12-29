#!/usr/bin/env python3
"""CLI entrypoint: run golden Champion-vs-Challenger promotion gate on an isolated MLflow store."""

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
    parser = argparse.ArgumentParser(description="Evaluate @challenger vs @champion and flip MLflow alias.")
    parser.add_argument("--store-dir", type=Path, default=None)
    parser.add_argument("--model-name", default="credit-risk-cd")
    parser.add_argument("--min-f1", type=float, default=0.78)
    parser.add_argument("--max-p95-ms", type=float, default=15.0)
    args = parser.parse_args()

    def _run(target_dir: Path, bootstrap: bool) -> dict[str, object]:
        client, _, artifacts_dir = create_isolated_mlflow_client(target_dir)
        train_df, golden_df = build_credit_risk_datasets(seed=42)
        if bootstrap:
            train_export_and_register_challenger(
                client,
                artifacts_dir,
                args.model_name,
                train_df,
                golden_df,
                git_sha="bootstrap-v1",
            )
        decision = evaluate_and_promote_challenger(
            client,
            args.model_name,
            golden_df,
            min_f1=args.min_f1,
            max_p95_ms=args.max_p95_ms,
        )
        return decision.model_dump()

    if args.store_dir is not None:
        result = _run(args.store_dir, bootstrap=False)
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t08_p2_gate_") as tmp:
            result = _run(Path(tmp), bootstrap=True)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
