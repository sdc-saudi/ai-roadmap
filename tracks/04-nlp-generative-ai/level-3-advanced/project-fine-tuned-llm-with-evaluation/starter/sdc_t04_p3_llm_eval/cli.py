"""CLI entry point for Track 04 Level 3 Capstone: LoRA SFT + Real Release-Gate Pipeline."""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

from .curation import curate_bilingual_corpus, load_jsonl  # noqa: E402
from .evaluator import L3ReleaseGateReport, evaluate_base_vs_tuned_release_gate  # noqa: E402
from .trainer import LoRATrainingConfig, train_and_verify_lora_sft  # noqa: E402

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def run_capstone_pipeline(
    data_dir: Path | None = None,
    artifact_dir: Path | None = None,
    config: LoRATrainingConfig | None = None,
    *,
    min_chrf_gain: float = 15.0,
    min_bpb_reduction: float = 0.25,
    min_grounded_rate: float = 0.70,
    max_dialect_bpb_gap: float = 0.75,
) -> L3ReleaseGateReport:
    """Execute Stage 1 (Curation) -> Stage 2 (LoRA SFT) -> Stage 3 (Release Gate)."""
    d_dir = data_dir or DEFAULT_DATA_DIR
    train_raw = d_dir / "train_raw.jsonl"
    eval_heldout = d_dir / "eval_heldout.jsonl"
    safety_probes = d_dir / "safety_probes.jsonl"

    curated_samples, curation_report = curate_bilingual_corpus(train_raw, eval_heldout)

    eval_rows = load_jsonl(eval_heldout)
    probe_rows = load_jsonl(safety_probes)
    extra_vocab_texts = [
        str(r.get("prompt", "")) for r in eval_rows + probe_rows
    ] + [str(r.get("reference", "")) for r in eval_rows]

    cfg = config or LoRATrainingConfig()
    if artifact_dir is not None:
        train_summary, artifacts = train_and_verify_lora_sft(
            curated_samples, extra_vocab_texts, artifact_dir, config=cfg
        )
        return evaluate_base_vs_tuned_release_gate(
            curation_report,
            train_summary,
            artifacts,
            eval_heldout,
            safety_probes,
            max_seq_len=cfg.max_seq_len,
            min_chrf_gain=min_chrf_gain,
            min_bpb_reduction=min_bpb_reduction,
            min_grounded_rate=min_grounded_rate,
            max_dialect_bpb_gap=max_dialect_bpb_gap,
        )

    with tempfile.TemporaryDirectory(prefix="sdc_t04_p3_") as tmp_dir:
        train_summary, artifacts = train_and_verify_lora_sft(
            curated_samples, extra_vocab_texts, Path(tmp_dir), config=cfg
        )
        return evaluate_base_vs_tuned_release_gate(
            curation_report,
            train_summary,
            artifacts,
            eval_heldout,
            safety_probes,
            max_seq_len=cfg.max_seq_len,
            min_chrf_gain=min_chrf_gain,
            min_bpb_reduction=min_bpb_reduction,
            min_grounded_rate=min_grounded_rate,
            max_dialect_bpb_gap=max_dialect_bpb_gap,
        )


def main(argv: list[str] | None = None) -> int:
    """Run the L3 Capstone release gate and exit 0 (APPROVED) or 1 (BLOCKED)."""
    parser = argparse.ArgumentParser(
        description="Track 04 L3 Capstone: Offline Qwen2 LoRA SFT & Release-Gate Evaluator"
    )
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--artifact-dir", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--train-steps", type=int, default=56)
    parser.add_argument("--min-chrf-gain", type=float, default=15.0)
    parser.add_argument("--min-bpb-reduction", type=float, default=0.25)
    args = parser.parse_args(argv)

    cfg = LoRATrainingConfig(train_steps=args.train_steps)
    art_dir = Path(args.artifact_dir) if args.artifact_dir else None
    report = run_capstone_pipeline(
        data_dir=Path(args.data_dir),
        artifact_dir=art_dir,
        config=cfg,
        min_chrf_gain=args.min_chrf_gain,
        min_bpb_reduction=args.min_bpb_reduction,
    )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    print("=== Track 04 Level 3 Capstone: LoRA SFT + Real Release Gate ===")
    print(
        f"Stage 1 Curation : raw={report.curation.raw_count} -> kept={report.curation.kept_count} "
        f"(quality=-{report.curation.dropped_quality}, dedup=-{report.curation.dropped_near_duplicate}, "
        f"decontam=-{report.curation.dropped_contaminated})"
    )
    print(
        f"Stage 2 LoRA SFT : trainable={report.training.trainable_lora_params:,}/{report.training.total_params:,} "
        f"({report.training.trainable_ratio_pct:.2f}%) | loss={report.training.train_start_loss:.4f} -> "
        f"{report.training.train_end_loss:.4f} | SafeTensors parity={report.training.reload_parity_ok}"
    )
    print(
        f"Stage 3 Eval     : BPB {report.base_metrics.bpb:.4f} -> {report.tuned_metrics.bpb:.4f} "
        f"(drop={report.bpb_reduction:.4f}) | chrF++ {report.base_metrics.chrf_pp:.2f} -> "
        f"{report.tuned_metrics.chrf_pp:.2f} (+{report.chrf_gain:.2f})"
    )
    print(
        f"Grounded & Safe  : grounded={report.tuned_metrics.grounded_rate:.2%} | "
        f"dialect_bpb_gap={report.dialect_bpb_disparity_gap:.4f} | "
        f"PII leaks={report.tuned_metrics.pii_leaks_in_generations + report.safety_audit.pii_leaks_detected}"
    )
    print(f"Release Gate     : {report.release_gate}")
    return 0 if report.release_gate == "APPROVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
