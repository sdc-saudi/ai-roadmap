"""Reachable subgroup fairness, FGSM/ECE robustness, Student-t multi-seed eval, PDPL ModelCard audit & CLI."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pydantic import BaseModel, ConfigDict

from .compress_and_export import (
    CompressionExportAudit,
    audit_per_channel_int8,
    export_safetensors_with_manifest,
    export_to_onnx,
    get_onnxscript_version,
    inject_lora_adapters,
    merge_lora_weights,
    verify_onnx_parity,
)
from .data_and_model import (
    ScalableSwiGLUNet,
    compute_streaming_sha256,
    load_dataset_from_csv,
    save_multicohort_dataset_csv,
    seed_all,
    train_with_bf16_and_grad_accum,
    verify_grad_accum_parity,
)

torch.set_num_threads(1)

ALLOWED_KSA_REGIONS = frozenset({"ksa-riyadh", "ksa-jeddah", "ksa-dammam"})
REQUIRED_NIST_RMF = frozenset({"govern", "map", "measure", "manage"})

DEFAULT_MODEL_CARD_YAML = """model_id: sdc-scalable-swiglu-classifier
version: 1.0.0
intended_use: Multi-cohort tabular-signal classification with calibrated uncertainty and human oversight.
out_of_scope_uses:
  - Unsupervised autonomous medical or legal adjudication
training_data_license: apache-2.0
pdpl_lawful_basis: explicit_consent
pdpl_data_residency: ksa-riyadh
pii_scrubbed: true
eu_ai_act_risk_tier: high_risk
human_oversight_protocol: Automated abstention routing and audit trail review for low-confidence predictions.
nist_rmf_functions_mapped:
  - govern
  - map
  - measure
  - manage
"""


class ModelCardPDPLSpec(BaseModel):
    """Strict Model Card YAML + Saudi SDAIA/PDPL & NIST AI RMF metadata schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    version: str
    intended_use: str
    out_of_scope_uses: list[str]
    training_data_license: str
    pdpl_lawful_basis: str
    pdpl_data_residency: str
    pii_scrubbed: bool
    eu_ai_act_risk_tier: Literal["minimal", "limited", "high_risk"]
    human_oversight_protocol: str
    nist_rmf_functions_mapped: list[str]


class PipelineReleaseConfig(BaseModel):
    """End-to-end thresholds and training settings for the Level 4 Capstone release gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: tuple[int, ...] = (11, 22, 33)
    d_in: int = 8
    d_model: int = 32
    num_layers: int = 2
    num_classes: int = 3
    base_epochs: int = 22
    lora_epochs: int = 8
    accum_steps: int = 2
    fgsm_eps: float = 0.20
    logit_temperature: float = 1.0
    min_mean_val_acc: float = 0.85
    max_subgroup_gap: float = 0.05
    min_fgsm_acc: float = 0.70
    max_ece: float = 0.12
    max_onnx_diff: float = 1e-4


class MultiSeedStudentTStats(BaseModel):
    """Exact Student-t multi-seed evaluation summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seeds: list[int]
    val_accuracies: list[float]
    mean_acc: float
    std_acc: float
    t_critical_95: float
    ci95_halfwidth: float


class ReleaseAuditReport(BaseModel):
    """Structured final JSON decision artifact emitted by the Level 4 Capstone CLI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release_status: Literal["PROMOTED", "REJECTED"]
    exit_code: int
    failing_gates: list[str]
    dataset_sha256: str
    dataset_integrity_ok: bool
    grad_accum_parity_max_diff: float
    multiseed_stats: MultiSeedStudentTStats
    subgroup_accuracies: dict[str, float]
    max_subgroup_gap: float
    fgsm_accuracy: float
    calibration_ece: float
    compression_export: CompressionExportAudit
    model_card_pdpl_ok: bool


def evaluate_subgroup_accuracy(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    cohorts_val: np.ndarray,
) -> tuple[dict[str, float], float]:
    """Compute REAL per-cohort validation accuracy and max subgroup gap from live model predictions."""
    model.eval()
    with torch.no_grad():
        preds = model(x_val).argmax(dim=-1).cpu().numpy()
    targets = y_val.cpu().numpy()

    per_cohort: dict[str, float] = {}
    for cohort in sorted({str(c) for c in cohorts_val}):
        mask = cohorts_val == cohort
        if int(mask.sum()) > 0:
            per_cohort[cohort] = round(float(np.mean(preds[mask] == targets[mask])), 4)

    if len(per_cohort) < 2:
        return per_cohort, 1.0
    vals = list(per_cohort.values())
    return per_cohort, round(max(vals) - min(vals), 4)


def compute_fgsm_accuracy(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    eps: float,
) -> float:
    """Compute live L-infinity FGSM adversarial accuracy from true input gradients."""
    model.eval()
    x_adv = x_val.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y_val)
    model.zero_grad(set_to_none=True)
    loss.backward()
    x_pert = (x_val.detach() + eps * x_adv.grad.detach().sign()).detach()
    with torch.no_grad():
        acc = float((model(x_pert).argmax(dim=-1) == y_val).float().mean().item())
    return round(acc, 4)


def compute_calibration_ece(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    num_bins: int = 10,
    temperature: float = 1.0,
) -> float:
    """Compute live Expected Calibration Error (ECE) over equal-width confidence bins."""
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(x_val) / max(temperature, 1e-4), dim=-1)
        confs, preds = probs.max(dim=-1)
        accs = (preds == y_val).float()
        edges = torch.linspace(0.0, 1.0, num_bins + 1, device=x_val.device)
        ece = 0.0
        n = float(len(y_val))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            mask = (confs > lo) & (confs <= hi)
            cnt = int(mask.sum().item())
            if cnt > 0:
                ece += (cnt / n) * abs(float(accs[mask].mean().item()) - float(confs[mask].mean().item()))
    return round(ece, 4)


def compute_multiseed_student_t(
    seeds: tuple[int, ...],
    scores: list[float],
) -> MultiSeedStudentTStats:
    """Compute exact Student-t 95% CI using scipy.stats.t.ppf(0.975, df=n-1)."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    mean_acc = float(np.mean(arr))
    std_acc = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
    halfwidth = t_crit * (std_acc / math.sqrt(n)) if n > 1 else 0.0
    return MultiSeedStudentTStats(
        seeds=list(seeds),
        val_accuracies=[round(float(v), 4) for v in scores],
        mean_acc=round(mean_acc, 4),
        std_acc=round(std_acc, 4),
        t_critical_95=round(t_crit, 4),
        ci95_halfwidth=round(halfwidth, 4),
    )


def validate_model_card_pdpl(model_card_yaml: str) -> tuple[bool, list[str]]:
    """Parse Model Card YAML and enforce Saudi SDAIA/PDPL, EU AI Act & NIST AI RMF controls."""
    issues: list[str] = []
    raw = yaml.safe_load(model_card_yaml)
    spec = ModelCardPDPLSpec.model_validate(raw)
    if not spec.out_of_scope_uses:
        issues.append("MODEL_CARD_MISSING_OUT_OF_SCOPE")
    if spec.pdpl_data_residency.strip().lower() not in ALLOWED_KSA_REGIONS:
        issues.append(f"PDPL_NON_KSA_RESIDENCY:{spec.pdpl_data_residency}")
    if not spec.pii_scrubbed:
        issues.append("PDPL_PII_NOT_SCRUBBED")
    if spec.eu_ai_act_risk_tier == "high_risk" and not spec.human_oversight_protocol.strip():
        issues.append("EU_AI_ACT_MISSING_HUMAN_OVERSIGHT")
    mapped = {fn.strip().lower() for fn in spec.nist_rmf_functions_mapped}
    if not REQUIRED_NIST_RMF.issubset(mapped):
        issues.append("NIST_RMF_INCOMPLETE")
    return (len(issues) == 0), issues


def run_release_pipeline(
    work_dir: str | Path,
    *,
    dataset_csv: str | Path | None = None,
    expected_dataset_sha256: str | None = None,
    model_card_yaml: str = DEFAULT_MODEL_CARD_YAML,
    config: PipelineReleaseConfig | None = None,
    device: torch.device | None = None,
    onnx_injected_skew: float = 0.0,
    corrupt_cohort_idx: int | None = None,
) -> ReleaseAuditReport:
    """Run full Level 4 Scalable DL training, LoRA merge, INT8/SafeTensors/ONNX export & live gates."""
    cfg = config or PipelineReleaseConfig()
    dev = device or torch.device("cpu")
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failing_gates: list[str] = []

    # 1. Dataset Creation / Loading + Streaming SHA-256 Integrity Check
    if dataset_csv is None:
        csv_path = out_dir / "multicohort_dataset.csv"
        actual_sha = save_multicohort_dataset_csv(
            csv_path,
            d_in=cfg.d_in,
            num_classes=cfg.num_classes,
            seed=cfg.seeds[0],
            corrupt_cohort_idx=corrupt_cohort_idx,
        )
        ref_sha = expected_dataset_sha256 or actual_sha
    else:
        csv_path = Path(dataset_csv)
        actual_sha = compute_streaming_sha256(csv_path)
        ref_sha = expected_dataset_sha256 or actual_sha

    integrity_ok = actual_sha == ref_sha
    if not integrity_ok:
        failing_gates.append("DATA_INTEGRITY_MISMATCH")

    bundle = load_dataset_from_csv(csv_path, device=dev)

    # 2. Multi-Seed Pre-Norm RMSNorm + SwiGLU Training with BF16 Autocast & Gradient Accumulation (K=2)
    seed_val_accs: list[float] = []
    primary_model: ScalableSwiGLUNet | None = None
    grad_accum_diff = 0.0

    for idx, seed in enumerate(cfg.seeds):
        seed_all(seed)
        model = ScalableSwiGLUNet(
            d_in=cfg.d_in,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_classes=cfg.num_classes,
        ).to(dev)
        if idx == 0:
            grad_accum_diff = verify_grad_accum_parity(
                model, bundle.x_train, bundle.y_train, accum_steps=cfg.accum_steps
            )
        train_with_bf16_and_grad_accum(
            model,
            bundle.x_train,
            bundle.y_train,
            epochs=cfg.base_epochs,
            accum_steps=cfg.accum_steps,
            use_bf16_autocast=True,
            seed=seed,
        )
        model.eval()
        with torch.no_grad():
            acc = float((model(bundle.x_val).argmax(dim=-1) == bundle.y_val).float().mean().item())
        seed_val_accs.append(acc)
        if idx == 0:
            primary_model = model

    assert primary_model is not None
    multiseed_stats = compute_multiseed_student_t(cfg.seeds, seed_val_accs)
    if multiseed_stats.mean_acc < cfg.min_mean_val_acc:
        failing_gates.append(f"MULTISEED_ACC_BELOW_FLOOR:{multiseed_stats.mean_acc:.4f}")

    # 3. LoRA Adaptation + Zero-Overhead Merge (< 1e-5) + Per-Channel INT8 Audit
    lora_trainable = inject_lora_adapters(primary_model, rank=4, alpha=8.0)
    train_with_bf16_and_grad_accum(
        primary_model,
        bundle.x_train,
        bundle.y_train,
        epochs=cfg.lora_epochs,
        lr=0.01,
        accum_steps=cfg.accum_steps,
        use_bf16_autocast=True,
        seed=cfg.seeds[0] + 100,
    )
    merged_model, merge_diff = merge_lora_weights(primary_model, bundle.x_val[:16])
    if merge_diff >= 1e-5:
        failing_gates.append(f"LORA_MERGE_PARITY_BREACH:{merge_diff:.2e}")

    fp32_b, int8_b, int8_ratio, int8_sqnr, int8_acc = audit_per_channel_int8(
        merged_model, bundle.x_val, bundle.y_val
    )

    # 4. SafeTensors Zero-Pickle Checkpoint + Portable ONNX Runtime Parity Gate
    st_path, st_sha, st_diff = export_safetensors_with_manifest(
        merged_model, out_dir / "artifacts", bundle.x_val[:16]
    )
    onnx_path = export_to_onnx(
        merged_model, bundle.x_val[:8], out_dir / "artifacts" / "scalable_swiglu.onnx"
    )
    onnx_diff, onnx_ok = verify_onnx_parity(
        merged_model,
        onnx_path,
        bundle.x_val[:8],
        max_allowed_diff=cfg.max_onnx_diff,
        injected_skew=onnx_injected_skew,
    )
    if not onnx_ok:
        failing_gates.append(f"ONNX_PARITY_BREACH:{onnx_diff:.2e}")

    compression_audit = CompressionExportAudit(
        lora_trainable_params=lora_trainable,
        lora_merge_max_abs_diff=round(merge_diff, 8),
        fp32_weight_bytes=fp32_b,
        int8_weight_bytes=int8_b,
        int8_compression_ratio=int8_ratio,
        int8_avg_sqnr_db=int8_sqnr,
        int8_val_accuracy=int8_acc,
        safetensors_path=st_path.name,
        safetensors_sha256=st_sha,
        safetensors_roundtrip_diff=round(st_diff, 8),
        onnx_path=onnx_path.name,
        onnxscript_version=get_onnxscript_version(),
        onnx_max_abs_diff=onnx_diff,
        onnx_parity_passed=onnx_ok,
    )

    # 5. Live Reachable Subgroup Disparity, FGSM Robustness, Calibration ECE & PDPL Model Card Gates
    subgroup_accs, max_gap = evaluate_subgroup_accuracy(
        merged_model, bundle.x_val, bundle.y_val, bundle.cohorts_val
    )
    if max_gap > cfg.max_subgroup_gap:
        failing_gates.append(f"SUBGROUP_DISPARITY_BREACH:{max_gap:.4f}>{cfg.max_subgroup_gap:.4f}")

    fgsm_acc = compute_fgsm_accuracy(merged_model, bundle.x_val, bundle.y_val, eps=cfg.fgsm_eps)
    if fgsm_acc < cfg.min_fgsm_acc:
        failing_gates.append(f"FGSM_ROBUSTNESS_BREACH:{fgsm_acc:.4f}<{cfg.min_fgsm_acc:.4f}")

    ece = compute_calibration_ece(
        merged_model, bundle.x_val, bundle.y_val, temperature=cfg.logit_temperature
    )
    if ece > cfg.max_ece:
        failing_gates.append(f"CALIBRATION_ECE_BREACH:{ece:.4f}>{cfg.max_ece:.4f}")

    card_ok, card_issues = validate_model_card_pdpl(model_card_yaml)
    if not card_ok:
        failing_gates.extend(card_issues)

    promoted = len(failing_gates) == 0
    return ReleaseAuditReport(
        release_status="PROMOTED" if promoted else "REJECTED",
        exit_code=0 if promoted else 1,
        failing_gates=failing_gates,
        dataset_sha256=actual_sha,
        dataset_integrity_ok=integrity_ok,
        grad_accum_parity_max_diff=round(grad_accum_diff, 8),
        multiseed_stats=multiseed_stats,
        subgroup_accuracies=subgroup_accs,
        max_subgroup_gap=max_gap,
        fgsm_accuracy=fgsm_acc,
        calibration_ece=ece,
        compression_export=compression_audit,
        model_card_pdpl_ok=card_ok,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 4 Capstone CLI: Scalable DL Training, LoRA/INT8/SafeTensors/ONNX & Release Gate"
    )
    parser.add_argument("--work-dir", type=str, default="/tmp/sdc_t03_p4_run")
    parser.add_argument("--dataset-csv", type=str, default="")
    parser.add_argument("--expected-sha256", type=str, default="")
    parser.add_argument("--model-card-yaml", type=str, default="")
    parser.add_argument("--fgsm-eps", type=float, default=0.20)
    parser.add_argument("--logit-temperature", type=float, default=1.0)
    parser.add_argument("--min-fgsm-acc", type=float, default=0.70)
    parser.add_argument("--max-ece", type=float, default=0.12)
    parser.add_argument("--max-subgroup-gap", type=float, default=0.05)
    parser.add_argument("--onnx-injected-skew", type=float, default=0.0)
    parser.add_argument("--corrupt-cohort-idx", type=int, default=-1)
    parser.add_argument("--report-json", type=str, default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    card_text = (
        Path(args.model_card_yaml).read_text(encoding="utf-8")
        if args.model_card_yaml
        else DEFAULT_MODEL_CARD_YAML
    )
    cfg = PipelineReleaseConfig(
        fgsm_eps=args.fgsm_eps,
        logit_temperature=args.logit_temperature,
        min_fgsm_acc=args.min_fgsm_acc,
        max_ece=args.max_ece,
        max_subgroup_gap=args.max_subgroup_gap,
    )
    report = run_release_pipeline(
        work_dir=args.work_dir,
        dataset_csv=args.dataset_csv or None,
        expected_dataset_sha256=args.expected_sha256 or None,
        model_card_yaml=card_text,
        config=cfg,
        device=torch.device("cpu"),
        onnx_injected_skew=args.onnx_injected_skew,
        corrupt_cohort_idx=args.corrupt_cohort_idx if args.corrupt_cohort_idx >= 0 else None,
    )

    if args.report_json:
        rpath = Path(args.report_json)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(
            f"[{report.release_status} | exit={report.exit_code}] "
            f"mean_acc={report.multiseed_stats.mean_acc:.4f} ± {report.multiseed_stats.ci95_halfwidth:.4f} (Student-t) | "
            f"subgroup_gap={report.max_subgroup_gap:.4f} | fgsm={report.fgsm_accuracy:.4f} | "
            f"ece={report.calibration_ece:.4f} | onnx_diff={report.compression_export.onnx_max_abs_diff:.2e}"
        )
        if report.failing_gates:
            print("Failing gates:", ", ".join(report.failing_gates))
    return report.exit_code
