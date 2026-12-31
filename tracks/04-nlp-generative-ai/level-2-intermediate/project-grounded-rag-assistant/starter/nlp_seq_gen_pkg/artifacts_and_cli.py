"""Stage 3: SafeTensors + SHA-256 Checkpoint Integrity, Unified L2NLPBenchmarkReport & CLI."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nlp_seq_gen_pkg.constrained_gen import ConstrainedGenResult, run_constrained_generation_stage
    from nlp_seq_gen_pkg.ner_crf import NerCrfStageResult, run_ner_crf_stage
else:
    from .constrained_gen import ConstrainedGenResult, run_constrained_generation_stage
    from .ner_crf import NerCrfStageResult, run_ner_crf_stage

torch.set_num_threads(1)


class L2CapstoneConfig(BaseModel):
    """Deterministic configuration for Track 04 Level 2 Capstone end-to-end pipeline."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    ner_vocab_size: int = Field(default=176, ge=64, le=1024)
    ner_train_steps: int = Field(default=45, ge=10, le=120)
    ner_lr: float = Field(default=1.5e-2, gt=0.0, le=0.2)
    gen_num_runs: int = Field(default=6, ge=2, le=20)


class ArtifactIntegrityReport(BaseModel):
    """SafeTensors save/reload verification with SHA-256 digest and exact tensor/logit parity."""

    model_config = ConfigDict(extra="forbid")

    ner_ckpt_sha256: str
    qwen_ckpt_sha256: str
    ner_max_weight_diff: float
    qwen_max_weight_diff: float
    ner_max_emission_diff: float
    qwen_max_logit_diff: float
    tamper_detected: bool


class L2NLPBenchmarkReport(BaseModel):
    """Complete Pydantic v2 (extra='forbid') release report for Track 04 Level 2 Capstone."""

    model_config = ConfigDict(extra="forbid")

    ner_crf: NerCrfStageResult
    constrained_gen: ConstrainedGenResult
    artifacts: ArtifactIntegrityReport


def sha256_file(file_path: Path, chunk_size: int = 65_536) -> str:
    """Compute streaming SHA-256 hex digest of a binary artifact."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def save_model_safetensors(model: nn.Module, path: Path) -> str:
    """Save contiguous CPU state_dict tensors via safetensors.torch and return SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(contiguous_state, str(path))
    return sha256_file(path)


def load_and_verify_safetensors(path: Path, expected_sha256: str) -> dict[str, torch.Tensor]:
    """Verify SHA-256 integrity before loading a SafeTensors checkpoint; raise ValueError on tamper."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"SafeTensors SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}")
    return load_file(str(path), device="cpu")


def _max_state_dict_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return max(float((a[k].float() - b[k].float()).abs().max().item()) for k in a)


def run_l2_capstone_pipeline(
    config: L2CapstoneConfig | None = None,
    checkpoint_dir: Path | None = None,
) -> L2NLPBenchmarkReport:
    """Run all three L2 Capstone stages: NER+CRF, Qwen2 FSM+Min-p+KV-Cache + BPB/chrF++, and SafeTensors audit."""
    cfg = config or L2CapstoneConfig()

    ner_res, ner_model, _, encoded_docs = run_ner_crf_stage(
        seed=cfg.seed,
        vocab_size=cfg.ner_vocab_size,
        train_steps=cfg.ner_train_steps,
        lr=cfg.ner_lr,
    )
    gen_res, qwen_model, _, prompt_ids = run_constrained_generation_stage(
        seed=cfg.seed,
        num_runs=cfg.gen_num_runs,
    )

    def _audit_checkpoints(base_dir: Path) -> ArtifactIntegrityReport:
        ner_path = base_dir / "ner_crf_model.safetensors"
        qwen_path = base_dir / "qwen2_constrained.safetensors"

        # Reference outputs before save
        ner_model.eval()
        qwen_model.eval()
        sample_doc = encoded_docs[0]
        sample_ner_ids = torch.tensor([sample_doc["input_ids"]], dtype=torch.long)
        with torch.no_grad():
            ref_emissions = ner_model.word_emissions(sample_ner_ids, sample_doc["first_subword_positions"])
            ref_logits = qwen_model(input_ids=prompt_ids, use_cache=False).logits

        ner_sha = save_model_safetensors(ner_model, ner_path)
        qwen_sha = save_model_safetensors(qwen_model, qwen_path)

        reloaded_ner_sd = load_and_verify_safetensors(ner_path, ner_sha)
        reloaded_qwen_sd = load_and_verify_safetensors(qwen_path, qwen_sha)

        ner_w_diff = _max_state_dict_diff(ner_model.state_dict(), reloaded_ner_sd)
        qwen_w_diff = _max_state_dict_diff(qwen_model.state_dict(), reloaded_qwen_sd)

        ner_model.load_state_dict(reloaded_ner_sd, strict=True)
        qwen_model.load_state_dict(reloaded_qwen_sd, strict=True)
        with torch.no_grad():
            new_emissions = ner_model.word_emissions(sample_ner_ids, sample_doc["first_subword_positions"])
            new_logits = qwen_model(input_ids=prompt_ids, use_cache=False).logits

        ner_em_diff = float((ref_emissions - new_emissions).abs().max().item())
        qwen_lg_diff = float((ref_logits - new_logits).abs().max().item())

        # Tamper-detection probe on an isolated copy (flip last byte -> must raise ValueError)
        tamper_path = base_dir / "tamper_probe.safetensors"
        raw_bytes = bytearray(qwen_path.read_bytes())
        raw_bytes[-1] ^= 0xFF
        tamper_path.write_bytes(bytes(raw_bytes))
        tamper_detected = False
        try:
            load_and_verify_safetensors(tamper_path, qwen_sha)
        except ValueError:
            tamper_detected = True

        return ArtifactIntegrityReport(
            ner_ckpt_sha256=ner_sha,
            qwen_ckpt_sha256=qwen_sha,
            ner_max_weight_diff=ner_w_diff,
            qwen_max_weight_diff=qwen_w_diff,
            ner_max_emission_diff=ner_em_diff,
            qwen_max_logit_diff=qwen_lg_diff,
            tamper_detected=tamper_detected,
        )

    if checkpoint_dir is not None:
        art_report = _audit_checkpoints(checkpoint_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t04_p2_") as tmp_dir:
            art_report = _audit_checkpoints(Path(tmp_dir))

    return L2NLPBenchmarkReport(
        ner_crf=ner_res,
        constrained_gen=gen_res,
        artifacts=art_report,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 04 Level 2 Capstone Benchmark & SafeTensors CLI")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON benchmark report.")
    args = parser.parse_args()

    report = run_l2_capstone_pipeline()
    print("=== Track 04 Level 2 Capstone: Bilingual NER+CRF + Qwen2 FSM Generation + SafeTensors ===")
    print(
        f"1) NER+CRF: loss {report.ner_crf.initial_crf_loss:.3f} -> {report.ner_crf.final_crf_loss:.3f} | "
        f"Strict Span F1={report.ner_crf.strict_span_f1:.4f} | "
        f"Illegal BIO: raw={report.ner_crf.unconstrained_illegal_transitions} -> CRF={report.ner_crf.crf_illegal_transitions}"
    )
    print(
        f"2) Constrained Gen: valid_rate unconstrained={report.constrained_gen.unconstrained_valid_rate:.2f} -> "
        f"FSM={report.constrained_gen.fsm_constrained_valid_rate:.2f} | "
        f"KV-Cache diff={report.constrained_gen.kv_cache_max_abs_diff:.2e} | "
        f"BPB={report.constrained_gen.tokenizer_fair_bpb:.3f} | Arabic chrF++={report.constrained_gen.arabic_chrf_pp:.2f}"
    )
    print(
        f"3) SafeTensors: NER sha256={report.artifacts.ner_ckpt_sha256[:16]}... "
        f"(max_diff={report.artifacts.ner_max_emission_diff:.1e}) | "
        f"Qwen2 sha256={report.artifacts.qwen_ckpt_sha256[:16]}... "
        f"(max_diff={report.artifacts.qwen_max_logit_diff:.1e}) | tamper_detected={report.artifacts.tamper_detected}"
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote Pydantic v2 L2NLPBenchmarkReport to {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
